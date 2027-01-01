"""No test hands a replaced hermes_lcm function or an open engine to the next one.

conftest.py runs it as the first fixture of every test (and of every file), so it ends last: whatever the other fixtures
undo is undone by then. A function that still differs from the start fails the test that left it and is put back. Engines
registered since the start leave the registry quietly: many tests never shut theirs down.
"""

import sys
import types
import weakref
from contextlib import contextmanager

import pytest

from hermes_lcm import engine_registry


def _named(owner):
    return [(vars(owner), owner, name, value) for name, value in vars(owner).items() if not name.startswith("__")
            and (callable(value) or isinstance(value, (types.ModuleType, property, staticmethod, classmethod)))]


# conftest.py has loaded every module of the plugin by now, and no test has run.
_MODULES = [module for name, module in sys.modules.items() if name.startswith("hermes_lcm.")]
_CLASSES = {value for module in _MODULES for value in vars(module).values()
            if isinstance(value, type) and value.__module__ == module.__name__}
_ORIGINALS = [entry for owner in (*_MODULES, *_CLASSES) for entry in _named(owner)]


def _replaced():
    now = {i: space.get(name) for i, (space, _, name, value) in enumerate(_ORIGINALS) if space.get(name) is not value}
    # diag_1753_capture.py wraps a whole test from outside its fixtures and undoes that itself.
    return {i: value for i, value in now.items() if getattr(value, "_diag_1753_original", None) is not _ORIGINALS[i][3]}


def _engines():
    with engine_registry._ACTIVE_ENGINE_REGISTRY_LOCK:
        # A session id can be reused in another home. Both engines still count as resident.
        registries = (
            engine_registry._ACTIVE_ENGINES_BY_SESSION_ID, engine_registry._ACTIVE_ENGINES_BY_CONVERSATION_ID,
            engine_registry._ACTIVE_ENGINES_BY_HOME_SESSION_ID, engine_registry._ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID,
        )
        return {id(engine): engine for registry in registries for engine in list(registry.values())}.values()


@contextmanager
def nothing_left_behind(file):
    before, engines = _replaced(), [weakref.ref(engine) for engine in _engines()]
    yield
    for engine in _engines():
        if not any(known() is engine for known in engines):
            engine_registry.unregister_engine_binding(engine)
    left = []
    for i, value in _replaced().items():
        if i not in before or before[i] is not value:  # None is a replacement as well
            _, owner, name, original = _ORIGINALS[i]
            left.append(f"{owner.__module__}.{owner.__qualname__}.{name}" if isinstance(owner, type) else f"{owner.__name__}.{name}")
            setattr(owner, name, before.get(i, original))
    if left:
        pytest.fail(f"{file} left replaced: {', '.join(sorted(left))}. A test must undo its replacement; one with monkeypatch of "
                    "something that conftest.py also replaces puts conftest.py's stand-in back.", pytrace=False)
