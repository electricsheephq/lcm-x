"""Profile ownership decisions for the engine's MessageStore binding."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from .sqlite_util import _temporary_sqlite_busy_timeout

logger = logging.getLogger(__name__)

STAMP_KEY = "profile:owner"
_logged = set()
_log_lock = threading.Lock()


def opener_profile(home: str) -> str | None:
    try:
        if home:
            from hermes_constants import profile_name_for_home

            return profile_name_for_home(home) or None
        from hermes_cli.profiles import current_profile_name

        return current_profile_name(default=None) or None
    except Exception:
        return None


def read_stamp(connection: sqlite3.Connection) -> str | None:
    try:
        row = connection.execute("SELECT value FROM metadata WHERE key = ?", (STAMP_KEY,)).fetchone()
    except sqlite3.OperationalError as exc:
        if str(exc) != "no such table: metadata":
            raise
        return None
    return (row[0] or None) if row else None


def _write_stamp(connection: sqlite3.Connection, profile: str, *, claim: bool = False) -> str | None:
    if connection.in_transaction:
        raise sqlite3.OperationalError("the store already has a transaction")
    connection.execute("SAVEPOINT lcm_profile_owner")
    try:
        on_conflict = "DO NOTHING" if claim else "DO UPDATE SET value = excluded.value"
        connection.execute(
            f"INSERT INTO metadata(key, value) VALUES(?, ?) ON CONFLICT(key) {on_conflict}",
            (STAMP_KEY, profile),
        )
        stamp = read_stamp(connection) if claim else profile
        connection.execute("RELEASE lcm_profile_owner")
        return stamp
    except sqlite3.Error:
        if connection.in_transaction:
            connection.execute("ROLLBACK TO lcm_profile_owner")
            connection.execute("RELEASE lcm_profile_owner")
        raise


class StoreOwnerRefused(RuntimeError):
    """The store is stamped for another profile or the opener is unknown."""


class StoreOwnerUnverified(StoreOwnerRefused):
    """The ownership check could not complete and may succeed on retry."""


@dataclass
class StoreGuard:
    configured_path: str
    home: str
    shared_allowed: bool
    profile: str | None = field(init=False)
    identity: str = field(init=False, default="")
    path_owner: bool = field(init=False, default=False)
    decision: str = field(init=False, default="")
    stamp: str | None = field(init=False, default=None)
    stamp_status: str = field(init=False, default="none")
    refusal: str = field(init=False, default="")
    # Evidence is held only by the creating engine while this store stays bound.
    pending_creator: str | None = None

    def __post_init__(self) -> None:
        self.profile = opener_profile(self.home)

    @property
    def key(self) -> tuple:
        return self.configured_path, self.home, self.shared_allowed, self.profile

    @property
    def source(self) -> str:
        if self.configured_path:
            return "config.database_path"
        return "hermes_home" if self.home else "default_home"

    def report(self) -> dict:
        return {
            "decision": self.decision, "stamp": self.stamp, "stamp_status": self.stamp_status,
            "profile": self.profile, "path_owner": self.path_owner,
            "shared_allowed": self.shared_allowed, "refusal": self.refusal,
        }

    def _refuse(self, decision: str) -> None:
        self.decision = decision
        self.refusal = (
            f"LCM-X refused database {self.identity} ({self.source}): {decision} ownership "
            f"(stamp profile: {self.stamp or 'unknown'}, opener profile: {self.profile or 'unknown'}). "
            "Point LCM_DATABASE_PATH or HERMES_HOME at this profile's own store, "
            "or set LCM_ALLOW_SHARED_DATABASE=true to share deliberately."
        )
        self.raise_refusal()

    def raise_refusal(self) -> None:
        error = StoreOwnerUnverified if self.decision == "unverified" else StoreOwnerRefused
        raise error(self.refusal)

    def __call__(self, identity: str, connection: sqlite3.Connection | None = None) -> None:
        self.identity = identity
        try:
            self.path_owner = bool(self.home and identity == str(Path(self.home).resolve() / "lcm.db"))
        except (OSError, RuntimeError, ValueError):
            self.path_owner = False
        if self.path_owner:
            self.decision = "own-path"  # D1
            return
        if self.shared_allowed:
            self.decision = "shared"  # D2
            if connection is None and self.configured_path and self.profile:
                self._mark_creator()
            return
        try:
            if connection is not None:
                self.stamp = read_stamp(connection)
            elif self._mark_creator():
                self.decision = "new"  # D4
                return
            else:
                with closing(sqlite3.connect(Path(identity).as_uri() + "?mode=ro", uri=True, timeout=5.0)) as probe:
                    self.stamp = read_stamp(probe)
        except (OSError, ValueError, sqlite3.Error):
            self._refuse("unverified")  # D3
        if self.stamp is None:
            # A warm retry of an unfinished creation still carries its D4 proof.
            self.decision = "new" if self.profile and self.pending_creator == self.profile else "unstamped"  # D5
        elif self.stamp == self.profile:
            self.decision = "stamp-match"  # D6
        else:
            self._refuse("foreign")  # D7

    def _mark_creator(self) -> bool:
        try:
            os.stat(self.identity)
        except FileNotFoundError:
            if self.configured_path:
                self.pending_creator = self.profile
            return True
        except OSError:
            if not self.shared_allowed:
                raise
        return False

    def finish(self, store, *, warm: bool = False) -> None:
        """Run after schema initialization (or against the already bound store)."""
        profile = self.profile
        with store._write_lock:
            try:
                connection = store.connection
                if self.path_owner or (warm and self.pending_creator and self.shared_allowed):
                    self.stamp = read_stamp(connection)
                creator = bool(profile and self.pending_creator == profile and self.stamp is None)
                if self.path_owner and profile and self.stamp != profile:
                    with _temporary_sqlite_busy_timeout([connection], 250):
                        _write_stamp(connection, profile)
                    if self.stamp is not None:
                        logger.warning("LCM-X re-stamped %s from profile %r to %r", self.identity, self.stamp, profile)
                    self.stamp = profile
                    self.stamp_status = "written"
                elif creator:
                    with _temporary_sqlite_busy_timeout([connection], 250):
                        self.stamp = _write_stamp(connection, profile, claim=True)
                    if self.stamp == profile:
                        self.stamp_status = "written"
                    elif self.stamp is None:
                        self.stamp_status = "pending"
                if self.stamp is not None:
                    self.pending_creator = None
            except sqlite3.Error as exc:
                self.stamp_status = "pending"
                logger.warning("LCM-X could not update the ownership stamp for %s: %s", self.identity, exc)
            else:
                if creator and self.stamp is not None and self.stamp != profile and not self.shared_allowed:
                    # The engine owns warm cleanup, including any pending tails.
                    if not warm:
                        store.close()
                    self._refuse("foreign")  # D7: another creator claimed the store first.
        if self.decision in {"shared", "unstamped"}:
            key = (self.decision, self.identity)
            with _log_lock:
                if key in _logged:
                    return
                _logged.add(key)
            if self.decision == "shared":
                logger.info("LCM-X deliberately sharing database %s (LCM_ALLOW_SHARED_DATABASE=true)", self.identity)
            else:
                logger.warning(
                    "LCM-X could not establish ownership of %s and will not claim it. "
                    "Move it to <home>/lcm.db or set LCM_ALLOW_SHARED_DATABASE=true to share deliberately.",
                    self.identity,
                )
