"""Set up the product's package name once, before any test of this folder imports it; and keep every test of this
folder off the real home and the real temp folder."""

import pytest

from bench.instruments.history_card.run import load_cells

load_cells()

from bench.instruments.memory_experiment import claude_route  # noqa: E402 - after the package name is set up

OPTED_OUT = ("test_live_one_case_through_the_whole_chain",)  # the live test: the real command line's login


@pytest.fixture(autouse=True)
def hermetic(request, monkeypatch, tmp_path):
    """Every test of this folder runs with HOME and HERMES_HOME a fresh private folder of its own (a test may set
    another temporary one over it), and a reach for the real home or the real temp folder fails; the live test
    alone opts out by name. On this machine the shell's own home is a real one: no test may run with it."""
    if request.node.originalname in OPTED_OUT:
        return
    tmp_path.chmod(0o700)
    home = tmp_path / "hermetic-home"
    home.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))

    def refuse():
        raise AssertionError("a test reached for a real folder")

    monkeypatch.setattr(claude_route, "password_home", refuse)
    monkeypatch.setattr(claude_route, "system_temp", refuse)
