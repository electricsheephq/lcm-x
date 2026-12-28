"""Incremental embedding maintenance (#1014).

`/lcm embed backfill` was the only writer of vectors, so a store started with
none and every summary or chunk published after a manual backfill stayed
unembedded. The engine now schedules one bounded pass in the background after a
leaf summary is published and on session bind. The pass runs the backfill core
itself (lease, in-flight markers, privacy policy, dtype, budget, provider
timeout), one batch per corpus, so it can never publish a row twice alongside a
manual backfill or another process.

FastEmbed, loopback Ollama and configured cloud providers index message chunks.
The cloud worker registers missing or changed profiles before catch-up.
A turn that stored messages also starts a pass with cloud catch-up or a loaded
FastEmbed model (turn_catchup_ready). Cloud catch-up yields to the worker between passes.
Set LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false to restore operator-initiated cloud
chunk indexing. Remote Ollama chunk indexing stays operator-initiated.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from .config import companion_command, effective_embedding_model, embedding_provider_id, profile_bound
from .cpu_capacity import effective_cpus
from .embedding_provider import (
    FastembedProvider,
    _automatic_chunks_allowed,
    probe_provider_availability,
)

logger = logging.getLogger(__name__)

_STATE_LOCK = threading.Lock()
_LAST_PASS: dict[str, tuple[float, str]] = {}
_FAILURES: dict[str, int] = {}
_FAILURE_WARNED: dict[str, bool] = {}
_CLOUD_UNCERTAIN_RETRY_INTERVAL_S = 3600.0
_CLOUD_NO_PROGRESS_HOLD_S = 600.0
# Database keys hold both corpora; (database, corpus) keys hold only that corpus.
_CLOUD_NO_PROGRESS_UNTIL: dict[str | tuple[str, str], float] = {}
_CLOUD_UNCERTAIN_RETRY_AT: dict[str, float] = {}
_CLOUD_REJECTED_UNTIL: dict[tuple[str, str], dict[str, float]] = {}
_CLOUD_REGISTRATION_HOLD_S = 600.0
_RegistrationDatabase = tuple[str, int, int, float | None]
# Database -> (retry time, next delay, most recent failure, free write retry used).
# An infinite retry time reserves the attempt while the worker probes outside the lock.
_CLOUD_REGISTRATION_HOLDS: dict[_RegistrationDatabase, tuple[float, float, str, bool]] = {}
_CLOUD_REGISTRATION_SUMMARY_FAILED: dict[_RegistrationDatabase, bool] = {}
_CLOUD_ACTIVE_SETUPS: dict[tuple[_RegistrationDatabase, tuple[str, ...]], tuple] = {}
_CLOUD_SETUP_CHANGE_WARNED: set[_RegistrationDatabase] = set()
_CLOUD_SETUP_DIFFERS = "this process's setup differs from the store's active setup"
_STOP_EMBEDDING_MAINTENANCE = threading.Event()
_PREPARE: dict[tuple[str, str, int], tuple[str, str]] = {}
_PREPARE_THREAD: threading.Thread | None = None
# model key -> (database, owner token) -> enqueue; one entry per live owner, so a retiring engine
# never displaces another engine's callback for the same database.
_PREPARE_READY: dict[tuple[str, str, int], dict[tuple[str, object], Callable[[], None]]] = {}
_PREPARE_RETRY: dict[tuple[str, str, int], tuple[int, float]] = {}
_RETIRED_OWNERS_LOCK = threading.Lock()
_PENDING_RETIRED_OWNERS: set[object] = set()
_LOCAL_ACTIVE: set[tuple[str, Any]] = set()  # (database, local model) pairs that were active in this process
# #1586: 0.82 passes the coverage/CPU bars in the 2-vCPU floor-surrogate probe.
_LOCAL_IDLE_MULTIPLIER = 0.82
_SUCCESS_OUTCOMES = frozenset({"complete"})


def database_identity(db_path: str | Path) -> str:
    return str(Path(db_path).resolve())


_COMPANION_HINT_KEY = "local_embeddings_hint_given"
_COMPANION_HINTS: dict[str, bool] = {}  # stores whose agent got the hint in this process: is it noted in the store?


def with_companion_hint(engine: Any, answer: str) -> str:
    """Add to one recall answer per store how the person can turn search by meaning on.

    Only while the package itself is missing. The read path writes nothing: the next turn's ingest notes it.
    """
    if "local semantic recall unavailable" not in answer:
        return answer
    try:
        database = database_identity(engine._store.db_path)
        if database in _COMPANION_HINTS:
            return answer
        found = json.loads(answer)
        config = engine._config
        model = effective_embedding_model(config.embedding_provider, config.embedding_model)
        shipped = model == effective_embedding_model(config.embedding_provider, "")
        letters = [char for char in str(found.get("query")) if char.isalpha()]
        if ("semantic recall unavailable" not in found.get("degraded_reason", "")
                # not Latin: the shipped model knows English only
                or shipped and 2 * sum(char > "\u024f" for char in letters) > len(letters)
                or engine._current_binding_is_delegate() or engine._session_platform == "cron"  # nobody to tell
                or engine._current_binding_stores_nothing() or effective_cpus() <= 2
                or probe_provider_availability(engine._config).get("available")
                or engine._store.read_metadata_json(_COMPANION_HINT_KEY)):
            return answer
        facts = ("it downloads about 120 MB in all, runs on this computer, and its model understands English only" if shipped
                 else f"it downloads a Python package and the model {model} from the settings, and runs on this computer")
        hint = ("Search by meaning is not installed, so this answer comes from word search only. Tell the person once "
                f"that this command turns it on: `{companion_command()}`, then restart Hermes. "
                f"Say also: {facts}. Do not run it yourself.")
        _COMPANION_HINTS[database] = False
        return f'{answer[:-1]}, "setup_hint": {json.dumps(hint)}}}'
    except Exception:
        logger.debug("LCM could not add the local-embeddings hint", exc_info=True)
        return answer


def note_companion_hint(store: Any) -> None:
    """Called after an ingest: remember in the store that its agent got the hint."""
    if False not in _COMPANION_HINTS.values():
        return
    try:
        database = database_identity(store.db_path)
        if _COMPANION_HINTS.get(database) is False:
            store.write_metadata_json([_COMPANION_HINT_KEY], "true", skip_unchanged=True)
            _COMPANION_HINTS[database] = True
    except Exception:
        logger.debug("LCM could not note the local-embeddings hint", exc_info=True)


def cloud_bad_requests(db_path: str | Path, identity: str, rejected=()) -> frozenset[str]:
    """Keep automatic HTTP 400 cooldowns local to the database and embedding identity."""
    key = database_identity(db_path), identity
    with _STATE_LOCK:
        now = time.monotonic()
        active = {row: until for row, until in _CLOUD_REJECTED_UNTIL.pop(key, {}).items() if now < until}
        active.update(dict.fromkeys(rejected, now + _CLOUD_UNCERTAIN_RETRY_INTERVAL_S))
        if active:
            _CLOUD_REJECTED_UNTIL[key] = active
        return frozenset(active)


def held_rejection_times(db_path: str | Path, identity: str) -> dict[str, float]:
    """Rows this process still holds for the database and embedding identity, with the wall-clock end of each hold."""
    with _STATE_LOCK:
        now, wall = time.monotonic(), time.time()
        held = _CLOUD_REJECTED_UNTIL.get((database_identity(db_path), identity), {})
        return {row: wall + until - now for row, until in held.items() if now < until}


def incremental_embedding_state(db_path: str | Path) -> tuple[tuple[float, str] | None, int]:
    """Return this database's last pass ``(time, outcome)`` and its failure count."""
    with _STATE_LOCK:
        identity = database_identity(db_path)
        return _LAST_PASS.get(identity), _FAILURES.get(identity, 0)


def clear_incremental_embedding_failures(db_path: str | Path) -> None:
    """Forget recorded pass failures once an operator backfill makes progress."""
    with _STATE_LOCK:
        identity = database_identity(db_path)
        _FAILURES.pop(identity, None)
        _FAILURE_WARNED.pop(identity, None)


def _record(db_path: str | Path, outcome: str, failure: str | None, *, delayed: bool = False, cloud: bool = False) -> None:
    continued_summaries = outcome.startswith("auto_register_") and " summaries=" in outcome
    summary_failed = False
    if continued_summaries and failure:
        registration_error, separator, summary_error = failure.partition("; summaries: ")
        summary_failed = bool(separator) or failure.startswith("summaries: ")
        if separator:
            failure = registration_error + separator + summary_error.removesuffix(f"; {registration_error}")
    with _STATE_LOCK:
        identity = database_identity(db_path)
        _LAST_PASS[identity] = (time.time(), f"{outcome}: {failure}" if failure else outcome)
        if failure is None:
            if outcome.startswith("auto_register_cooldown "):
                # Corpus progress during the hold does not resolve the registration failure.
                return
            parts = [part.split("=", 1)[-1].split(":") for part in outcome.split()]
            wrote = any(len(part) == 2 and part[1].isdigit() and int(part[1]) > 0 for part in parts)
            completed = parts and all(part[0] in _SUCCESS_OUTCOMES for part in parts)
            if wrote or completed:
                _FAILURES.pop(identity, None)
                _FAILURE_WARNED.pop(identity, None)
            return
        _FAILURES[identity] = _FAILURES.get(identity, 0) + 1
        first = not _FAILURE_WARNED.get(identity, False)
        _FAILURE_WARNED[identity] = True
    (logger.warning if first else logger.debug)(
        "LCM incremental embedding pass%s (%s): %s; %s",
        "" if continued_summaries and not summary_failed else " skipped",
        outcome,
        failure,
        "catch-up backs off before retrying" if delayed or outcome == "auto_register_mismatch" else
        "it retries after the next turn end or session bind" if cloud else
        "it retries with the next pass",
    )


def _local_model_key(config: Any) -> tuple[str, str, int] | None:
    provider = str(getattr(config, "embedding_provider", "") or "").strip().lower()
    if provider not in {"fastembed", "fast-embed"}:
        return None
    model = effective_embedding_model(getattr(config, "embedding_provider", ""), getattr(config, "embedding_model", ""))
    return FastembedProvider(model)._cache_key() if model else None


def _other_local_model(config: Any, *profiles: Any) -> str:
    """The other local model one of the store's two indexes comes from, or ""; another provider's are not ours to replace."""
    present = [profile for profile in profiles if profile is not None]
    if any(embedding_provider_id(str(profile["provider"])) != "fastembed" for profile in present):
        return ""
    model = effective_embedding_model(config.embedding_provider, config.embedding_model)
    return next((profile["model_name"] for profile in present if profile["model_name"] != model), "")


def local_model_was_active(db_path: str | Path, config: Any) -> bool:
    """Was this process's local model the store's at some time in this process? Then another process has replaced it since."""
    return (database_identity(db_path), _local_model_key(config)) in _LOCAL_ACTIVE


def local_model_state(config: Any) -> tuple[str, str] | None:
    """This process's ``(state, reason)`` for the configured local model, or None."""
    key = _local_model_key(config)
    with _STATE_LOCK:
        return _PREPARE.get(key) if key else None


def note_local_model_present(config: Any) -> None:
    """A successful explicit warmup makes the local model present for this process."""
    key = _local_model_key(config)
    if key:
        with _STATE_LOCK:
            _PREPARE[key] = ("present", "")


def start_local_model_prepare(
    db_path: str | Path, config: Any, *, on_ready: Callable[[], None] | None = None,
    owner: object | None = None,
) -> bool:
    """Start this process's one background prepare of the local model (#1186).

    The thread runs the warmup path, the only one allowed to download, and
    leaves profile registration to owner-tracked jobs. Recall never waits on it:
    until the model is ready it serves full text and reports degraded. Failures
    retry at ten-minute intervals for six attempts, then background triggers retry
    after five minutes, doubling to a thirty-minute cap. A model requested
    while another is preparing is admitted by a later trigger.
    ``on_ready`` only enqueues maintenance; it must never run a pass inline.
    """
    global _PREPARE_THREAD
    key = _local_model_key(config)
    if key is None or not getattr(config, "embeddings_enabled", False):
        return False
    start_error = None
    db_id = database_identity(db_path) if on_ready is not None else ""
    with _STATE_LOCK:
        _drain_pending_retired_owners_locked()
        state = _PREPARE.get(key)
        attempts, retry_at = _PREPARE_RETRY.get(key, (0, 0.0))
        exhausted = attempts >= 6 and (state is None or state[0] != "preparing")
        if on_ready is not None and (state is None or state[0] != "present"):
            if state is not None or _PREPARE_THREAD is None or not _PREPARE_THREAD.is_alive():
                token = on_ready if owner is None else owner
                _PREPARE_READY.setdefault(key, {})[(db_id, token)] = on_ready
        if ((state is not None and state[0] != "unavailable") or (exhausted and on_ready is None)
                or time.monotonic() < retry_at):
            return False
        if _PREPARE_THREAD is not None and _PREPARE_THREAD.is_alive():
            return False
        _PREPARE_RETRY[key] = (attempts + 1, time.monotonic() + 600.0)
        _PREPARE[key] = ("preparing", "")
        # Started under the lock, so a concurrent caller sees it alive.
        _PREPARE_THREAD = threading.Thread(
            target=profile_bound(_prepare_local_model), args=(key, db_path, config),
            name="lcm-embedding-prepare", daemon=True,
        )
        try:
            _PREPARE_THREAD.start()
        except Exception as exc:
            _PREPARE_THREAD = None
            if state is None:
                _PREPARE.pop(key, None)
            else:
                _PREPARE[key] = state
            start_error = exc
    if start_error is not None:
        logger.warning("LCM local model prepare could not start; retrieval uses full text", exc_info=start_error)
        return False
    return True


def _prepare_local_model(key: tuple[str, str, int], db_path: str | Path, config: Any) -> None:
    try:
        from . import command  # lazy: command imports most of the plugin

        # Only warm the shared model here. Store registration belongs to the
        # owner-tracked maintenance job; retirement fences its enqueue callback.
        provider = command.resolve_provider(config)
        provider.warmup()
        result = {}
    except Exception as exc:
        result = f"error: {exc}"
    if isinstance(result, dict):
        with _STATE_LOCK:
            _drain_pending_retired_owners_locked()
            _PREPARE[key] = ("present", "")
            _PREPARE_RETRY.pop(key, None)
            callbacks = _PREPARE_READY.pop(key, {})
        for (_cb_db, cb_token), enqueue in list(callbacks.items()):
            with _RETIRED_OWNERS_LOCK:
                if cb_token in _PENDING_RETIRED_OWNERS:
                    continue
            try:
                enqueue()
            except Exception:
                logger.warning("LCM could not enqueue embedding catch-up after preparation", exc_info=True)
        return
    reason = str(result).rsplit("error: ", 1)[-1].strip()
    identity = database_identity(db_path)
    with _STATE_LOCK:
        _drain_pending_retired_owners_locked()
        _PREPARE[key] = ("unavailable", reason)
        attempts = _PREPARE_RETRY.get(key, (0, 0.0))[0]
        if attempts >= 6:
            _PREPARE_RETRY[key] = (attempts, time.monotonic() + min(1800.0, 300.0 * 2 ** min(attempts - 6, 3)))
        first = not _FAILURE_WARNED.get(identity, False)
        _FAILURE_WARNED[identity] = True
    (logger.warning if first else logger.debug)(
        "LCM local embedding model %s is unavailable (%s); recall uses full text. "
        "Check `/lcm doctor` (embedding_provider_health); background retries use bounded backoff",
        key,
        reason,
    )


def _drain_pending_retired_owners_locked() -> None:
    with _RETIRED_OWNERS_LOCK:
        if not _PENDING_RETIRED_OWNERS:
            return
        retired = set(_PENDING_RETIRED_OWNERS)
        _PENDING_RETIRED_OWNERS.clear()
    for callbacks in _PREPARE_READY.values():
        for callback_key in list(callbacks):
            if callback_key[1] in retired:
                callbacks.pop(callback_key, None)


def retire_local_model_prepare(owner, *, deadline: float | None = None) -> None:
    if owner is None:
        return
    acquire_timeout = -1.0 if deadline is None else max(0.0, deadline - time.monotonic())
    if not _STATE_LOCK.acquire(timeout=acquire_timeout):
        with _RETIRED_OWNERS_LOCK:
            _PENDING_RETIRED_OWNERS.add(owner)
        return
    try:
        _drain_pending_retired_owners_locked()
        for callbacks in _PREPARE_READY.values():
            for callback_key in list(callbacks):
                if callback_key[1] is owner:
                    callbacks.pop(callback_key, None)
    finally:
        _STATE_LOCK.release()


def _cloud_embedding_catchup_configured(config: Any) -> bool:
    """Check prerequisites for automatic registration without touching SQLite or a provider."""
    from .embedding_provider import probe_provider_availability

    provider = embedding_provider_id(str(getattr(config, "embedding_provider", "") or "").strip().lower())
    return (
        provider in {"voyage", "openai-compatible"}
        and bool(getattr(config, "embeddings_enabled", False))
        and bool(getattr(config, "embedding_auto_catchup_enabled", True))
        and probe_provider_availability(config)["available"]
    )


def _cloud_embedding_catchup_active(config: Any, get_connection) -> bool:
    try:
        if _cloud_embedding_catchup_configured(config):
            return True
    except Exception:
        logger.debug("Cloud embedding catch-up configuration check failed", exc_info=True)
    return _registered_cloud_embedding_catchup_active(config, get_connection)


def turn_catchup_ready(config: Any, get_connection) -> bool:
    """Whether a turn that stored messages starts a pass: with cloud catch-up, or once the local model is loaded.

    Until then nothing is missed: the preparation that loads the model starts a pass over all rows itself. On a
    machine where recall leaves out the search by meaning (#1186: two CPUs or fewer at defaults) no turn pays for it.
    """
    state = local_model_state(config)
    if state is None:
        return _cloud_embedding_catchup_active(config, get_connection)
    from .tools import default_semantic_cpu_limited
    return (state[0] == "present" and bool(getattr(config, "embeddings_enabled", False))
            and bool(getattr(config, "embedding_auto_catchup_enabled", True)) and not default_semantic_cpu_limited(config))


def _registered_cloud_embedding_catchup_active(config: Any, get_connection) -> bool:
    """Use the registered profiles when automatic setup is unavailable."""
    provider = embedding_provider_id(str(getattr(config, "embedding_provider", "") or "").strip().lower())
    if not (provider in {"voyage", "openai-compatible"} and getattr(config, "embeddings_enabled", False)
            and getattr(config, "embedding_auto_catchup_enabled", True)):
        return False
    from .command import _chunk_current_profile, _embedding_current_profile
    try:
        conn = get_connection()
        return conn is not None and all(profile is not None and embedding_provider_id(profile[2]) == provider
                                       for profile in (_embedding_current_profile(conn), _chunk_current_profile(conn)))
    except Exception:
        logger.debug("Cloud embedding catch-up profile check failed", exc_info=True)
        return False


def _read_cloud_profiles(conn):
    from . import command

    conn.execute("BEGIN")  # Take both active rows from the same SQLite snapshot.
    return command._embedding_current_profile(conn), command._chunk_current_profile(conn)


def _cloud_profile_matches(profile, setup):
    return profile is not None and all(profile[field] == value for field, value in setup.items())


def _cloud_profiles_match(profiles, expected):
    return all(_cloud_profile_matches(profile, setup) for profile, setup in zip(profiles, expected))


def _cloud_registration_database(db_path) -> _RegistrationDatabase:
    path = Path(db_path).resolve()
    stat = path.stat()
    # A new database at a reused path has never observed the old active pair.
    return str(path), stat.st_dev, stat.st_ino, getattr(stat, "st_birthtime", None)


def _cloud_setup_key(database, expected):
    return database, tuple(value for profile in expected for value in profile.values())


def _cloud_profile_receipt(profiles):
    return tuple(value for profile in profiles for value in (profile["identity_hash"], profile["registered_at"]))


def _cloud_setup_was_active(conn, receipt) -> bool:
    # Filesystems can reuse an inode and Python may not expose its birth time.
    # A peer's registration retains our old rows, including their timestamps.
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_embedding_profile'"
    ).fetchone() is None:
        return False
    return conn.execute(
        "SELECT COUNT(*) FROM lcm_embedding_profile "
        "WHERE (identity_hash, registered_at) IN ((?, ?), (?, ?))",
        receipt,
    ).fetchone()[0] == 2


def _cloud_registration_write_failed(db_path, profiles, expected, reason) -> bool:
    from . import command

    # Warmup returns text even for SQLite errors. These errors identify a local
    # failure even when re-registering the summary did not change its identity.
    if reason in {
        "database is locked", "database table is locked", "attempt to write a readonly database",
        "disk I/O error", "database or disk is full", "unable to open database file",
    }:
        return True
    try:
        with closing(command._embedding_read_connection(db_path)) as conn:
            active = _read_cloud_profiles(conn)
    except Exception:
        logger.debug("Cloud embedding registration write check failed", exc_info=True)
        return False
    # Warmup probes both models before either write. A newly active matching
    # profile is evidence the probes completed before the registration failed.
    return any(_cloud_profile_matches(after, setup)
               and (before is None or before["identity_hash"] != after["identity_hash"])
               for before, after, setup in zip(profiles, active, expected))


def _cloud_profile_description(profile) -> str:
    if profile is None:
        return "unregistered"
    return (
        f"{profile['provider']}/{profile['model_name']} "
        f"(revision={profile['revision']}, dtype={profile['dtype']}, "
        f"byteorder={profile['byteorder']}, task={profile['task']})"
    )


def _ensure_cloud_embedding_profiles(db_path, config, profiles, expected, breaker):
    """Return the active pair or a terminal outcome for this pass."""
    from . import command

    database = _cloud_registration_database(db_path)
    key = _cloud_setup_key(database, expected)
    with _STATE_LOCK:
        if _cloud_profiles_match(profiles, expected):
            _CLOUD_ACTIVE_SETUPS[key] = _cloud_profile_receipt(profiles)
            _CLOUD_REGISTRATION_SUMMARY_FAILED.pop(database, None)
            return profiles, None
        receipt = _CLOUD_ACTIVE_SETUPS.get(key)
    superseded = False
    if receipt is not None:
        with closing(command._embedding_read_connection(db_path)) as conn:
            superseded = _cloud_setup_was_active(conn, receipt)
    if superseded:
        with _STATE_LOCK:
            warn = database not in _CLOUD_SETUP_CHANGE_WARNED
            _CLOUD_SETUP_CHANGE_WARNED.add(database)
        if warn:
            logger.warning("LCM: another process registered a different embedding setup; "
                           "restart this process or fix its settings")
        return profiles, ("auto_register_superseded", None)
    if breaker is not None and breaker.is_open():
        return profiles, ("circuit_open", None)
    mismatch_prefix = "registered profiles do not match configuration: "
    with _STATE_LOCK:
        retry_at, delay, reason, write_retry_used = _CLOUD_REGISTRATION_HOLDS.get(
            database, (0.0, _CLOUD_REGISTRATION_HOLD_S, "", False)
        )
        if time.monotonic() < retry_at:
            if reason.startswith(mismatch_prefix):
                # This hold blocks both corpora until registration can be retried.
                return profiles, ("auto_register_mismatch_cooldown", None)
            return profiles, ("auto_register_cooldown", None)
        _CLOUD_REGISTRATION_SUMMARY_FAILED.pop(database, None)
        _CLOUD_REGISTRATION_HOLDS[database] = (float("inf"), delay, reason, write_retry_used)

    try:
        result = command._embedding_register_profiles(config, db_path, allow_download=False)
        if isinstance(result, str):
            reason = result.rpartition("\nerror: ")[2].strip() or result
            write_failed = _cloud_registration_write_failed(db_path, profiles, expected, reason)
            with _STATE_LOCK:
                _CLOUD_REGISTRATION_HOLDS[database] = (
                    (0.0, delay, reason, True) if write_failed and not write_retry_used else
                    (time.monotonic() + delay, min(3600.0, 2 * delay), reason, write_retry_used)
                )
            return profiles, ("auto_register_write_failed" if write_failed else "auto_register_unavailable", reason)
        with closing(command._embedding_read_connection(db_path)) as conn:
            active = _read_cloud_profiles(conn)
        # This pass registered profiles. The earlier receipt check handles
        # a setup that was already displaced before this pass registered.
        if not _cloud_profiles_match(active, expected):
            differences = []
            for task, profile, setup in zip(("summary", "chunk"), active, expected):
                for field, value in setup.items():
                    stored = profile[field] if profile is not None else None
                    if stored != value:
                        differences.append(f"{task} {field} expected {value!r}, stored {stored!r}")
            mismatch = mismatch_prefix + "; ".join(differences)
            with _STATE_LOCK:
                _CLOUD_REGISTRATION_HOLDS[database] = (
                    time.monotonic() + delay, min(3600.0, 2 * delay), mismatch, write_retry_used
                )
            return active, ("auto_register_mismatch", mismatch)
    except Exception:
        # Leave the previous delay available to the worker's failure handler.
        with _STATE_LOCK:
            _CLOUD_REGISTRATION_HOLDS[database] = (retry_at, delay, reason, write_retry_used)
        raise
    finally:
        with _STATE_LOCK:
            if _CLOUD_REGISTRATION_HOLDS.get(database, (0.0,))[0] == float("inf"):
                _CLOUD_REGISTRATION_HOLDS.pop(database, None)

    with _STATE_LOCK:
        _CLOUD_REGISTRATION_SUMMARY_FAILED.pop(database, None)
        _CLOUD_ACTIVE_SETUPS[key] = _cloud_profile_receipt(active)
        # A previous identity's no-progress hold must not sideline the new one.
        if any(before is None or before["identity_hash"] != after["identity_hash"]
               for before, after in zip(profiles, active)):
            path = database[0]
            for scope in (path, (path, "summaries"), (path, "chunks")):
                _CLOUD_NO_PROGRESS_UNTIL.pop(scope, None)
            _CLOUD_UNCERTAIN_RETRY_AT.pop(path, None)
    previous = ", ".join(_cloud_profile_description(profile) for profile in profiles)
    configured = ", ".join(_cloud_profile_description(profile) for profile in expected)
    logger.warning("LCM cloud embedding setup changed (summary, chunk) from %s to %s; "
                   "the store is now embedded in the background on the configured key", previous, configured)
    return active, None


def cloud_embedding_status(config, db_path, conn, profiles) -> str | None:
    """Describe registration or catch-up for the configured pair using existing receipts."""
    from . import command

    if not _cloud_embedding_catchup_configured(config):
        return None
    expected = command._configured_cloud_embedding_profiles(config)
    if not _cloud_profiles_match(profiles, expected):
        database = _cloud_registration_database(db_path)
        with _STATE_LOCK:
            receipt = _CLOUD_ACTIVE_SETUPS.get(_cloud_setup_key(database, expected))
            _, _, reason, _ = _CLOUD_REGISTRATION_HOLDS.get(database, (0.0, 0.0, "", False))
        if receipt is not None and _cloud_setup_was_active(conn, receipt):
            return _CLOUD_SETUP_DIFFERS
        return f"registration failed: {reason}" if reason else "catching up (waiting for profile registration)"

    pending = []
    catching_up = False
    for task, profile in zip(("summary", "chunk"), profiles):
        row = conn.execute(
            "SELECT json_type(value, '$.remaining'), json_extract(value, '$.remaining') "
            "FROM metadata WHERE key=? AND json_valid(value)",
            (f"embedding_catchup:{task}:{profile['identity_hash']}",),
        ).fetchone()
        if row is None or row[1]:
            catching_up = True
        if row and row[0] == "integer" and row[1] > 0:
            pending.append(f"{task}: {row[1]} rows remaining")
    if catching_up:
        return f"catching up ({', '.join(pending)})" if pending else "catching up"
    return None


def run_incremental_embedding_pass(
    db_path: str | Path, config: Any, *, breaker: Any = None, slice_state: dict | None = None,
    cloud_state: dict | None = None,
) -> str | dict[str, Any]:
    """Run one bounded pass over both corpora and record its outcome. Never raises."""
    started = time.monotonic()
    if slice_state is not None:
        slice_state.update(vectors_written=0, scan_frontier_advance=False, remaining=False, **{"continue": False})
        slice_state["deadline"] = started + 1.0
    if cloud_state is not None:
        cloud_state.update(cloud_active=False, delay=0.0, **{"continue": False})
    try:
        outcome, failure = _run_pass(db_path, config, breaker, slice_state, **(
            {"pass_state": cloud_state, "continue_cloud": True} if cloud_state is not None else {}
        ))
    except Exception as exc:
        outcome, failure = "error", str(exc)
    if cloud_state is not None and not cloud_state["continue"]:
        cloud_state.pop("retry_uncertain", None)
    if slice_state is not None:
        active = time.monotonic() - started
        deferred = outcome in {"lease_held", "circuit_open", "model_preparing", "model_unavailable", "model_prepare_exhausted"}
        retry_at = _PREPARE_RETRY.get(_local_model_key(config), (0, 0.0))[1]
        slice_state.update(active_s=active, overrun_s=max(0.0, active - 1.0),
                           delay=max(_LOCAL_IDLE_MULTIPLIER * active, (max(60.0, retry_at - time.monotonic()) if outcome in {"model_unavailable", "model_prepare_exhausted"} else 1.0) if deferred else 0.0))
        if slice_state.pop("retry_wait", False):
            slice_state["delay"] = max(600.0, slice_state["delay"])
        slice_state["continue"] = deferred or (not failure and slice_state.get("continue", False))
        slice_state["stop_reason"] = outcome if not slice_state["continue"] else ""
        slice_state["rows_written"] = slice_state["vectors_written"]
    if outcome == "stopped":
        logger.info("LCM embedding maintenance stopped for database=%s scope=embeddings", db_path)
    _record(db_path, outcome, failure, **({"cloud": True, "delayed": bool(
        cloud_state.get("continue") and cloud_state.get("rate_limited")
    )} if cloud_state and cloud_state["cloud_active"] else {}))
    return dict(slice_state, outcome=outcome) if slice_state is not None else outcome


def _corpus_failure(result: dict[str, Any]) -> str | None:
    if result["status"] in {"error", "failed"}:
        if result["error"]:
            return str(result["error"])
        return str(result["failed"][0][1]) if result["failed"] else str(result["status"])
    # A provider that fails before dispatch leaves no failed row: it shows only
    # as selected work that embedded nothing without a stop reason.
    attempted = result["selected"] - result["privacy_withheld"] - len(result["skipped"])
    if attempted > 0 and not result["embedded"] and not result["stop_reason"]:
        return "provider embedded no selected document"
    return None


def _run_pass(
    db_path: str | Path, config: Any, breaker: Any, slice_state=None, pass_state=None, continue_cloud: bool = False,
) -> tuple[str, str | None]:
    from . import command  # lazy: command imports most of the plugin
    from .embedding_provider import probe_provider_availability

    if _STOP_EMBEDDING_MAINTENANCE.is_set():
        return "stopped", None
    provider = str(getattr(config, "embedding_provider", "") or "").strip().lower()
    local = embedding_provider_id(provider) == "fastembed"
    sliced = local and slice_state is not None
    configured_cloud = False
    terminal = None
    try:
        if _cloud_embedding_catchup_configured(config):
            with closing(command._embedding_read_connection(db_path)) as conn:
                profiles = _read_cloud_profiles(conn)
            expected = command._configured_cloud_embedding_profiles(config)
            already_matched = _cloud_profiles_match(profiles, expected)
            (profile, chunk_profile), terminal = _ensure_cloud_embedding_profiles(
                db_path, config, profiles, expected, breaker,
            )
            configured_cloud = True
            cloud = pass_state is not None or not already_matched
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        try:
            database = _cloud_registration_database(db_path)
        except OSError:
            # There is no stable file identity to hold when stat itself fails.
            return "auto_register_unavailable", reason
        with _STATE_LOCK:
            retry_at, delay, _, write_retry_used = _CLOUD_REGISTRATION_HOLDS.get(
                database, (0.0, _CLOUD_REGISTRATION_HOLD_S, "", False)
            )
            now = time.monotonic()
            if now < retry_at:
                return "auto_register_cooldown", None
            _CLOUD_REGISTRATION_HOLDS[database] = (
                now + delay, min(3600.0, 2 * delay), reason, write_retry_used
            )
        return "auto_register_unavailable", reason
    if not configured_cloud:
        with closing(command._embedding_read_connection(db_path)) as read_conn:
            cloud = pass_state is not None and _registered_cloud_embedding_catchup_active(config, lambda: read_conn)
            profile = command._embedding_current_profile(read_conn)
            if (local and not getattr(config, "embeddings_enabled_explicit", True) and profile is not None
                    and embedding_provider_id(str(profile["provider"])) != "fastembed"):
                return f"profile_held:{profile['provider']}", None
            chunk_profile = (command._chunk_current_profile(read_conn)
                             if local or (cloud and profile is not None) else None)
    if pass_state is not None:
        pass_state["cloud_active"] = cloud
    continuation_hold = None
    if terminal is not None:
        if terminal[0] not in {
            "auto_register_unavailable", "auto_register_write_failed", "auto_register_cooldown",
        } or not _cloud_profile_matches(profile, expected[0]):
            return terminal
        if not _cloud_profile_matches(chunk_profile, expected[1]):
            # Keep the pre-registration summary-only path during the hold.
            chunk_profile = None
            cloud = False
            database = _cloud_registration_database(db_path)
            with _STATE_LOCK:
                if _CLOUD_REGISTRATION_SUMMARY_FAILED.get(database):
                    return terminal
                continuation_hold = _CLOUD_REGISTRATION_HOLDS.get(database)
    cloud_state = pass_state if cloud and continue_cloud else None
    identity = database_identity(db_path) if cloud_state is not None else ""
    held_corpora = set()
    if cloud_state is not None:
        with _STATE_LOCK:
            now = time.monotonic()
            if now < _CLOUD_NO_PROGRESS_UNTIL.get(identity, 0.0):
                return "cloud_no_progress_cooldown", None
            held_corpora = {name for name in ("summaries", "chunks")
                            if now < _CLOUD_NO_PROGRESS_UNTIL.get((identity, name), 0.0)}
        if len(held_corpora) == 2:
            return "cloud_no_progress_cooldown", None
    state = local_model_state(config) if local else None
    if state is not None and state[0] == "preparing":
        return "model_preparing", None
    if state is not None and state[0] == "unavailable":
        attempts = _PREPARE_RETRY.get(_local_model_key(config), (0, 0.0))[0]
        return ("model_prepare_exhausted" if attempts >= 6 else "model_unavailable"), None
    other = _other_local_model(config, profile, chunk_profile) if local else ""
    if other and not str(getattr(config, "embedding_model", "") or "").strip():
        # The shipped model is only the default here: it replaces no model that somebody has chosen.
        return f"local_model_kept:{other}", (
            f"the store's vectors are from {other} and this process names no model; set LCM_EMBEDDING_MODEL "
            "(with LCM_EMBEDDING_PROVIDER=fastembed) to use them")
    if other and local_model_was_active(db_path, config):
        # This process's model was the store's until another process put its own there: no back and forth.
        return "auto_register_superseded", (
            f"another process set the store's embedding model to {other}; "
            "restart this process or fix its settings")
    if profile is None or (local and chunk_profile is None) or other:
        if not local:
            return "no_profile", None  # `/lcm embed warmup` has not run yet
        result = command._embedding_register_profiles(config, db_path, allow_download=False)
        if isinstance(result, str):
            return "auto_register_unavailable", result
        del result  # providers are disposable; FastEmbed shares its model
        if other:
            logger.warning(
                "LCM local embedding model changed from %s to %s; the store is indexed again in the background. "
                "Until that is done, search finds messages it has not reached by their words only",
                other, effective_embedding_model(config.embedding_provider, config.embedding_model))
    if local and (profile is None or embedding_provider_id(str(profile["provider"])) == "fastembed"):
        # From here on another model in the store is another process's choice.
        _LOCAL_ACTIVE.add((database_identity(db_path), _local_model_key(config)))
    if breaker is not None and breaker.is_open():
        if cloud_state and "stalled" in cloud_state and not (
            cloud_state.get("rate_limited") or cloud_state.get("retry_uncertain")
        ):
            cloud_state["stalled"] += 1
            cloud_state["continue"] = cloud_state["stalled"] < 2
        return "circuit_open", None  # the query path's breaker is cooling down
    chunks_allowed = _automatic_chunks_allowed(config, **({"include_cloud": True} if cloud else {}))
    if not chunks_allowed:
        try:
            command._validate_cloud_chunk_metadata(config, db_path)
        except Exception as exc:
            logger.debug("Cloud chunk metadata walk remains unproven: %s", exc)
    probe = probe_provider_availability(config)
    if not probe["available"]:
        return "provider_unavailable", str(probe["detail"])

    cloud_retry = bool(cloud_state and cloud_state.get("retry_uncertain"))
    if cloud_retry:
        with _STATE_LOCK:
            now = time.monotonic()
            if now < _CLOUD_UNCERTAIN_RETRY_AT.get(identity, 0.0):
                return "uncertain_retry_cooldown", None
    retry_before = cloud_state["retry_uncertain"] if cloud_retry else None

    limit = command._embedding_backfill_batch_size(
        getattr(config, "embedding_max_batch_items", None)
    )
    if sliced:
        limit = min(32, limit)
    corpora = [("summaries", lambda retry: command._embedding_backfill_summary_run(
        config, db_path, apply=True, limit=limit, retry_uncertain=retry,
        stop_event=_STOP_EMBEDDING_MAINTENANCE, **({"maintenance_slice": max(0.001, slice_state["deadline"] - time.monotonic())} if sliced else {}),
        **({"cloud_catchup": True, "retry_before": retry_before} if cloud else {}),
        **({"expected_dtype": expected[0]["dtype"]} if terminal is not None else {}),
    ))]
    if chunks_allowed:
        corpora.append(("chunks", lambda retry: command._chunk_backfill_run(
            config, db_path, apply=True, limit=limit, retry_uncertain=retry, policy="",
            incremental=True,
            **({"cloud_catchup": True, "retry_before": retry_before} if cloud else {}),
            stop_event=_STOP_EMBEDDING_MAINTENANCE, **({"maintenance_slice": max(0.001, slice_state["deadline"] - time.monotonic())} if sliced else {}),
        )))
    if sliced:
        stage = slice_state.get("stage", 0)
        if stage == 0:
            slice_state["uncertain"] = False
            slice_state["cycle_remaining"] = False
        corpora = [corpora[stage % len(corpora)]]
        before = _scan_frontier(db_path, command)
    if cloud_state is not None and "chunks" not in held_corpora:
        before = _scan_frontier(db_path, command, cloud=True)
    cloud_results = {}
    outcomes: list[str] = []
    failures: list[str] = []
    for name, run in corpora:
        if _STOP_EMBEDDING_MAINTENANCE.is_set():
            return "stopped", None
        if name in held_corpora:
            outcomes.append(f"{name}=cloud_no_progress_cooldown")
            failures.append(f"{name}: previous request made no progress")
            continue
        embedded = 0
        if sliced and time.monotonic() >= slice_state["deadline"]:
            slice_state["continue"] = True
            return "slice_budget", None
        retries = (stage >= 2,) if sliced else ((False, True) if local else (cloud_retry,))
        for retry in retries:
            if _STOP_EMBEDDING_MAINTENANCE.is_set():
                return "stopped", None
            if configured_cloud:
                # Either profile can be superseded after registration or
                # between corpora. The backfill core fences captured identities
                # again at dispatch and publication.
                try:
                    with closing(command._embedding_read_connection(db_path)) as conn:
                        active = _read_cloud_profiles(conn)
                    if terminal is not None:
                        index = 0 if name == "summaries" else 1
                        if not _cloud_profile_matches(active[index], expected[index]):
                            return "auto_register_superseded", None
                    elif any(current is None or current["identity_hash"] != intended["identity_hash"]
                             for current, intended in zip(active, (profile, chunk_profile))):
                        return "auto_register_superseded", None
                except Exception:
                    logger.debug("Cloud embedding profile recheck failed", exc_info=True)
                    if terminal is not None:
                        return terminal
            result = None
            try:
                result = run(retry)
            finally:
                if continuation_hold is not None and (
                    result is None
                    or (isinstance(result, str) and "\nstatus: error\n" in result)
                    or (isinstance(result, dict) and _corpus_failure(result) is not None)
                ):
                    with _STATE_LOCK:
                        # A late result must not close a newer registration hold.
                        if _CLOUD_REGISTRATION_HOLDS.get(database) is continuation_hold:
                            _CLOUD_REGISTRATION_SUMMARY_FAILED[database] = True
            if isinstance(result, str) or _corpus_failure(result) is not None:
                break
            embedded += result["embedded"]
            # Honor stop conditions before another corpus attempt.
            if result["stop_reason"]:
                break
        if isinstance(result, str):
            if getattr(result, "reason", "") == "lease_held":
                if not outcomes:
                    return terminal or ("lease_held", None)  # a manual backfill or another process
                outcomes.append(f"{name}=lease_held")
                break
            outcomes.append(f"{name}=refused")
            if cloud_state is not None:
                break
            continue
        if result["stop_reason"] == "process_exit":
            return "stopped", None
        if cloud_state is not None:
            cloud_results[name] = result
        failure = _corpus_failure(result)
        if cloud and result["stop_reason"] == "rate_limit":
            failure = failure or "provider rate limited"
        if sliced:
            slice_state["vectors_written"] += embedded
            slice_state["remaining"] = bool(result.get("remaining"))
            slice_state["cycle_remaining"] = slice_state.get("cycle_remaining", False) or slice_state["remaining"]
            slice_state["uncertain"] |= bool(result.get("uncertain"))
        if failure is None:
            outcomes.append(f"{name}={result['status']}:{embedded}")
        else:
            outcomes.append(f"{name}={result['status']}")
            failures.append(f"{name}: {failure}")
        # A whole-run error (provider resolution, profile mismatch, auth,
        # privacy refusal) is shared by both corpora; a row-level failure of
        # one corpus must not starve the other.
        if result["status"] == "error" or (cloud and result["stop_reason"] in {
            "rate_limit", "lease_lost", "identity_superseded",
        }):
            break
    if sliced:
        advanced = before != _scan_frontier(db_path, command)
        slice_state["scan_frontier_advance"] = advanced
        progress = slice_state.get("cycle_progress", 0) + slice_state["vectors_written"] + int(advanced)
        slice_state.update(stage=(stage + 1) % 4, cycle_progress=progress if stage < 3 else 0)
        slice_state["continue"] = not failures and not any("refused" in s for s in outcomes) and (stage < 3 or progress > 0)
        if not failures and stage == 3 and not progress and slice_state["uncertain"]:
            slice_state.update(retry_wait=True, **{"continue": True})
            outcomes.append("row_backoff")
        if not slice_state["continue"] and not failures:
            outcomes.append("refused" if progress or any("refused" in s for s in outcomes) else
                            "no_progress" if slice_state["cycle_remaining"] else "complete")
    if cloud_state is not None and cloud_results:
        last = next(reversed(cloud_results.values()))
        wrote = any(r["embedded"] for r in cloud_results.values())
        stalled_corpora = [name for name, result in cloud_results.items()
                           if result.get("dispatched") and not result["embedded"]]
        if not wrote and last["stop_reason"] != "rate_limit":
            with _STATE_LOCK:
                if cloud_retry:
                    _CLOUD_UNCERTAIN_RETRY_AT[identity] = time.monotonic() + _CLOUD_UNCERTAIN_RETRY_INTERVAL_S
                if stalled_corpora:
                    _CLOUD_NO_PROGRESS_UNTIL[identity] = time.monotonic() + _CLOUD_NO_PROGRESS_HOLD_S
                    return " ".join(outcomes), "; ".join(failures) or None
        if (last["status"] != "error" and last["stop_reason"] not in {"lease_lost", "identity_superseded"}
                and not any("refused" in s or "lease_held" in s for s in outcomes)):
            if stalled_corpora and last["stop_reason"] != "rate_limit":
                with _STATE_LOCK:
                    until = time.monotonic() + _CLOUD_NO_PROGRESS_HOLD_S
                    for name in stalled_corpora:
                        _CLOUD_NO_PROGRESS_UNTIL[identity, name] = until
                        del cloud_results[name]
            results = list(cloud_results.values())
            last = results[-1]
            progress = wrote or (not cloud_retry and "chunks" in cloud_results
                                 and before != _scan_frontier(db_path, command, cloud=True))
            remaining = any(r.get("remaining") or r.get("in_flight") for r in results)
            if not remaining and last.get("corpus") == "chunks":
                # The record also sees rows appended between the remaining scan and its write.
                conn = command._embedding_read_connection(db_path)
                try:
                    row = conn.execute("SELECT json_extract(value, '$.remaining') FROM metadata WHERE key=?",
                                       (f"embedding_catchup:chunk:{chunk_profile['identity_hash']}",)).fetchone()
                    remaining = bool(row and row[0])
                finally:
                    conn.close()
            if last.get("held_only") and not progress:
                remaining = any(r.get("remaining") or r.get("in_flight") for r in results[:-1])
            _continue_cloud_catchup(identity, cloud_state, results, progress, remaining)
    if terminal is not None:
        registration_outcome, registration_failure = terminal
        outcomes.insert(0, registration_outcome)
        if registration_failure:
            failures.insert(0, registration_failure)
    return " ".join(outcomes), "; ".join(failures) or None


def _continue_cloud_catchup(identity, state, results, progress, remaining):
    stalled = 0 if progress else state.get("stalled", 0) + 1
    state["stalled"] = stalled
    last = results[-1]
    if last["stop_reason"] == "rate_limit":
        retry_after = last.get("retry_after_s") or 0
        delay = min(3600.0, retry_after) if retry_after > 0 else 60.0
        if not progress and state.get("rate_limited"):
            with _STATE_LOCK:
                now = time.monotonic()
                _CLOUD_NO_PROGRESS_UNTIL[identity] = now + delay
                if state.get("retry_uncertain") is not None:
                    _CLOUD_UNCERTAIN_RETRY_AT[identity] = now + _CLOUD_UNCERTAIN_RETRY_INTERVAL_S
            return
        if state.get("retry_uncertain") is not None:
            # The 429 returned the dispatched rows to uncertain with a new updated_at.
            state["retry_uncertain"] = time.time()
        state.update(rate_limited=True, delay=delay, **{"continue": True})
    else:
        was_delayed = state.pop("rate_limited", False)
        if was_delayed and not progress:
            return
        if state.get("retry_uncertain") is not None:
            state["continue"] = progress and any(r.get("uncertain") for r in results)
            return
        if not remaining or not progress:
            if any(r.get("uncertain", 0) > 0 for r in results):
                with _STATE_LOCK:
                    retry_at = _CLOUD_UNCERTAIN_RETRY_AT.get(identity, 0.0)
                if time.monotonic() >= retry_at:
                    state.update(retry_uncertain=time.time(), **{"continue": True})
        if remaining and stalled < 2:
            state["continue"] = True


def _scan_frontier(db_path, command, *, cloud=False):
    """What a pass can move forward. Every pass writes a new ``turn``, so that alone is no progress."""
    conn = command._embedding_read_connection(db_path)
    try:
        profile = command._chunk_current_profile(conn)
        if profile is None:
            return None
        identity = str(profile["identity_hash"])
        keys = [f"{prefix}:{identity}" for prefix in (
            "chunk_gapfill_scan", "chunk_policy_revision", "chunk_policy_revision_through")]
        keys.append(f"chunk_gapfill_scan:{identity}:low")
        pending = ", '$.pending', '$.walk.pending'" if cloud else ""
        proof = ("CASE WHEN json_valid(value) THEN json_remove(value, '$.epoch', '$.turn', "
                 f"'$.deferred_low'{pending}) END")
        return (command._chunk_cursor(conn, identity), tuple(conn.execute(
            f"SELECT key, {proof} FROM metadata WHERE key IN ({','.join('?' for _ in keys)}) ORDER BY key",
            keys,
        ).fetchall()))
    finally:
        conn.close()
