"""Set up the product's package name once, before any test of this folder imports it; and keep every test of this
folder, and every fixture of any scope, off the real home, the real temp folder and the real Git configuration."""

import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

GIT = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}  # Git reads no system and no global config
NAMES = ("HOME", "HERMES_HOME", "XDG_CONFIG_HOME")
CREATED = None  # the session's folder, when this process made it (it alone removes it, at the session's end)
if "MEMORY_EXPERIMENT_TEST_HOME" not in os.environ:  # at this file's import: before the test modules, in every worker
    os.environ["MEMORY_EXPERIMENT_TEST_REAL"] = json.dumps({n: os.environ.get(n) for n in (*NAMES, *GIT)})  # first
    CREATED = tempfile.mkdtemp(prefix="me-home")  # mode 700
    os.environ.update(dict.fromkeys((*NAMES, "MEMORY_EXPERIMENT_TEST_HOME"), CREATED), **GIT)
SAVED = json.loads(os.environ["MEMORY_EXPERIMENT_TEST_REAL"])  # the real values, handed on to the workers too
from bench.instruments.history_card.run import load_cells  # noqa: E402 - after the environment is set

load_cells()

from bench.instruments.memory_experiment import claude_route  # noqa: E402 - after the package name is set up

# The live test (the real command line's login) is the one exception: its file and its name together. It takes the
# real values back itself, from what ``hermetic_session`` saved, and only it.
OPTED_OUT = ((Path(__file__).resolve().with_name("test_route.py"), "test_live_one_case_through_the_whole_chain"),)


def refuse():
    raise AssertionError("a test reached for a real folder")


def opted_out(node):
    return (Path(str(node.path)).resolve(), node.originalname) in OPTED_OUT


if getattr(claude_route.password_home, "real", None) is None:  # at import too, once: before any module or fixture
    refuse.real = SimpleNamespace(password_home=claude_route.password_home, system_temp=claude_route.system_temp)
    claude_route.password_home = claude_route.system_temp = refuse
REAL = claude_route.password_home.real  # the real functions, saved before any refusal (a later import of this file)
REFUSAL = claude_route.password_home  # the one refusal of this process


def refusing():
    return claude_route.password_home is REFUSAL and claude_route.system_temp is REFUSAL


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    """The session's folder, removed by the process that made it, by the literal path it made, after every
    fixture's end (under xdist, the controller, after its workers)."""
    if CREATED is not None:
        shutil.rmtree(CREATED, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def hermetic_session():
    """Before any fixture of a narrower scope (``built``, ``stores``, ``ran``...): HOME, HERMES_HOME and
    XDG_CONFIG_HOME a private folder of the session, Git kept off any system or global config, and the real home and
    the real temp folder refuse. Returns what it replaced (the live test's, and only its)."""
    saved = SimpleNamespace(home=Path(os.environ["MEMORY_EXPERIMENT_TEST_HOME"]), environ=SAVED,  # set at import
                            password_home=REAL.password_home, system_temp=REAL.system_temp)  # saved before refusing
    patch = pytest.MonkeyPatch()  # installed at this file's import; again here, as before
    patch.setattr(claude_route, "password_home", REFUSAL)
    patch.setattr(claude_route, "system_temp", REFUSAL)
    assert refusing()
    yield saved
    patch.undo()


@pytest.fixture(scope="module", autouse=True)
def hermetic_module(hermetic_session):
    """Every module's own fixtures run with the session's folder and the refusals in place (checked here, first)."""
    assert os.environ.get("HOME") == str(hermetic_session.home) == os.environ.get("HERMES_HOME")
    assert refusing()
    assert all(os.environ.get(name) == value for name, value in GIT.items())


@pytest.fixture(autouse=True)
def hermetic(request, monkeypatch, tmp_path, hermetic_session):
    """Every test of this folder runs with HOME and HERMES_HOME a fresh private folder of its own (a test may set
    another temporary one over it); the session's refusals and Git settings stay. On this machine the shell's own
    home is a real one: no test, and no fixture, may run with it."""
    if opted_out(request.node):
        return
    tmp_path.chmod(0o700)
    home = tmp_path / "hermetic-home"
    home.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
