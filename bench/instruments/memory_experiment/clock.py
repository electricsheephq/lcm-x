"""Every clock on the reading path at one moment T, for the length of a call (README, "Clocks on the reading
path"). Product code is not changed: the process's wall clock, the ``datetime`` names of the product's modules and
the database's own "now" on every connection opened meanwhile are swapped for clocks that read T."""

import atexit
import importlib
import sqlite3
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

# The database's date and time functions; each reads "now" when given it, or no time value at all.
SQL_CLOCKS = ("strftime", "datetime", "date", "time", "julianday", "unixepoch")
ALL = ("wall", "calendar", "database")
PARTS = ALL  # the clocks that ``at`` sets; the tests take each out
LOCK = threading.RLock()
# One private connection for the whole process that computes the database clocks; it is never closed, so that a
# connection opened at T keeps its clock after the block ends and after the clock is entered again.
REAL, REAL_LOCK = sqlite3.connect(":memory:", check_same_thread=False), threading.Lock()
atexit.register(REAL.close)


READING_PATH = ("engine", "mcp_reader", "tools", "readonly_store", "summary_prefix", "summary_stamps",
                "rollup_periods", "recent", "inspect_tools", "externalize", "guidance", "tool_registry")


class AnyTime(type):
    """The type of the ``datetime`` put into the product's modules: every ordinary time is an instance of it, as it is
    of the class it stands in for (the product checks times made outside the clock, too)."""

    def __instancecheck__(cls, value):
        return isinstance(value, datetime)


def _product_modules():
    return [module for name, module in list(sys.modules.items())
            if module is not None and (name == "hermes_lcm" or name.startswith("hermes_lcm."))]


def _sql_clock(name, now, real, lock):
    """``name`` with "now" read as ``now()``, computed by SQLite itself on a private connection."""
    first = 1 if name == "strftime" else 0

    def function(*args):
        args = list(args)
        if len(args) <= first:  # no time value means now
            args.append("now")
        if isinstance(args[first], str) and args[first].strip().lower() == "now":
            args[first:first + 1] = [repr(float(now())), "unixepoch"]
        with lock:
            return real.execute(f"SELECT {name}({', '.join('?' * len(args))})", args).fetchone()[0]

    return function


@contextmanager
def clocks(now, parts=None):
    """Every clock reads ``now()`` (seconds since the epoch): Python's wall clock, the product's ``datetime.now``
    and ``utcnow``, and the database's "now" in every connection opened inside the block."""
    parts = PARTS if parts is None else parts
    connect = sqlite3.connect

    class Frozen(datetime, metaclass=AnyTime):
        frozen = True

        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(now(), tz)

        @classmethod
        def utcnow(cls):
            return datetime.fromtimestamp(now(), timezone.utc).replace(tzinfo=None)

    def frozen_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        for name in SQL_CLOCKS:
            connection.create_function(name, -1, _sql_clock(name, now, REAL, REAL_LOCK))
        return connection

    with LOCK:
        if "hermes_lcm" in sys.modules:  # load the reading path first, so that its clocks are found
            for name in READING_PATH:
                importlib.import_module(f"hermes_lcm.{name}")
        loaded = {id(module) for module in _product_modules()}
        targets = {} if "calendar" not in parts else {module: module.datetime for module in _product_modules()
                   if getattr(module, "datetime", None) is datetime
                   or getattr(getattr(module, "datetime", None), "frozen", False)}
        try:
            with ExitStack() as stack:
                if "wall" in parts:
                    stack.enter_context(patch("time.time", lambda: float(now())))
                    stack.enter_context(patch("time.time_ns", lambda: int(now() * 1e9)))
                if "database" in parts:
                    stack.enter_context(patch.object(sqlite3, "connect", frozen_connect))
                for module in targets:
                    module.datetime = Frozen
                yield
        finally:
            for module, previous in targets.items():
                module.datetime = previous
        late = sorted(module.__name__ for module in _product_modules() if id(module) not in loaded)
        if late:  # its clock was not set during the call
            raise RuntimeError("a product module was first loaded while the clocks read T: " + ", ".join(late))


def at(moment):
    """Every clock at T."""
    return clocks(lambda: moment)


def shifted(seconds):
    """Every clock moved by ``seconds`` from the real one (the tests' other world)."""
    wall = time.time
    return clocks(lambda: wall() + seconds, ALL)
