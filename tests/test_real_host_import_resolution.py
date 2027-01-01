"""Every Hermes import in LCM-X's production code resolves on the host source tree under test (#3587, #2498).

Set LCM_REAL_HERMES_SRC to a pinned Hermes checkout. The check is static: it parses both trees and never
imports the host. An import that fails inside a ``try`` goes unnoticed at run time, which is how the move of
``split_user_originated_turn`` in Hermes v1.0.0 stayed hidden for weeks (#3587).
"""

import ast
import importlib
import os
from pathlib import Path
import sys

import pytest

from tests.real_host import retired_rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
# Not the plugin's importable code: test, bench and tooling trees, and the evidence scripts under docs.
NON_PRODUCTION = frozenset({"tests", "bench", "benchmarking", "benchmarks", "adapters", "scripts", "fixtures",
                            "docs", "__pycache__"})
# Hermes top-level modules LCM-X imports. Any other top-level module of the host tree under test counts too.
HERMES_ROOTS = frozenset({"agent", "gateway", "hermes_cli", "hermes_constants", "session_rules"})

# The homes of one function across Hermes versions. The code tries each in turn, so one it imports must resolve.
ALTERNATIVES = (
    # engine.py _host_summary_carrier_split: v1.0.0 moved the turn rules to session_rules.turns.
    (("session_rules.turns", "split_user_originated_turn"),
     ("agent.context_compressor", "split_user_originated_turn")),
    # compaction.py _host_has_post_tool_reanchor and tokens.py _host_image_price: v1.1.2 moved both functions and left
    # modules that forward to them (NousResearch/hermes-agent scripts/move/generate_shims.py).
    (("agent.compaction.turn.preflight_flow", "compress_after_tool_results"),
     ("agent.turn_preflight", "compress_after_tool_results")),
    (("agent.compaction.context_accounting", "current_image_token_cost"),
     ("agent.image_token_cost", "current_image_token_cost")),
)
# Imports a supported host lacks by design, each made in a guard that falls back. An entry is exempt on every
# host, so a later move of that name is not caught. Empty since the Hermes 1.0.3 floor (#3586): every pinned host
# has the model-only key, the one entry it held.
OPTIONAL = {}


def _top_level_modules(tree):
    return {p.stem for p in tree.glob("*.py")} | {p.parent.name for p in tree.glob("*/__init__.py")}


def collect_host_imports(repo, roots):
    """(file:line, module, name) for each import of a module under ``roots``; name is "" for a module import.
    A literal ``import_module("m")`` carries the name read straight off it: ``.name`` or ``getattr(.., "name")``."""
    sites = []
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames if d not in NON_PRODUCTION and not d.startswith("."))
        for filename in sorted(f for f in filenames if f.endswith(".py")):
            path = Path(dirpath, filename)
            where = path.relative_to(repo).as_posix()
            tree, read = ast.parse(path.read_text(encoding="utf-8"), filename=where), {}
            for node in ast.walk(tree):  # breadth first: a parent comes before the call it reads from
                if isinstance(node, ast.Attribute):
                    read[id(node.value)] = node.attr
                elif (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "getattr"
                      and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                      and isinstance(node.args[1].value, str)):
                    read[id(node.args[0])] = node.args[1].value
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    found = [(node.module, "" if a.name == "*" else a.name) for a in node.names]
                elif isinstance(node, ast.Import):
                    found = [(a.name, "") for a in node.names]
                elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
                      and isinstance(node.args[0].value, str)
                      and getattr(node.func, "attr", getattr(node.func, "id", None)) == "import_module"):
                    found = [(node.args[0].value, read.get(id(node), ""))]
                else:
                    continue
                sites += [(f"{where}:{node.lineno}", module, name) for module, name in found
                          if module.split(".")[0] in roots]
    return sites


def _module_file(src, module):
    base = src.joinpath(*module.split("."))
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)


def _bound_names(body):
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in getattr(node, "targets", None) or [node.target]:
                yield from (leaf.id for leaf in ast.walk(target) if isinstance(leaf, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            yield from (alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Try):
            yield from _bound_names(node.body + node.orelse + node.finalbody
                                    + [n for handler in node.handlers for n in handler.body])
        elif isinstance(node, ast.If) and getattr(node.test, "id", getattr(node.test, "attr", "")) != "TYPE_CHECKING":
            yield from _bound_names(node.body + node.orelse)


def resolve(src, module, name):
    """None when ``from module import name`` (``import module`` for an empty name) resolves in ``src``, else why not.
    A name served only by a module ``__getattr__`` (the host's revert-scheduled compat shims) does not count."""
    path = _module_file(src, module)
    if path is None:
        return f"host has no module {module}"
    if not name or name in set(_bound_names(ast.parse(path.read_text(encoding="utf-8")).body)):
        return None
    if path.name == "__init__.py" and _module_file(src, f"{module}.{name}"):
        return None
    return f"host module {module} does not define {name}"


def unresolved(src, sites, alternatives=ALTERNATIVES, optional=OPTIONAL):
    """One message per import site that fails on ``src`` and that neither a group nor ``optional`` covers.
    A group covers its sites when one of its members that LCM-X imports resolves."""
    imported = {(module, name) for _, module, name in sites}
    grouped = {key for group in alternatives for key in group}
    problems = [f"{where}: {why}" for where, module, name in sites
                if (module, name) not in grouped and (module, name) not in optional
                and (why := resolve(src, module, name))]
    for group in alternatives:
        tried = [key for key in group if key in imported]
        if tried and all(resolve(src, *key) for key in tried):
            problems += [f"{where}: {resolve(src, module, name)}, and no other home of it resolves"
                         for where, module, name in sites if (module, name) in tried]
    return problems


@pytest.mark.skipif(not os.environ.get("LCM_REAL_HERMES_SRC"), reason="LCM_REAL_HERMES_SRC is not set")
def test_every_hermes_import_resolves_on_the_host():
    src = Path(os.environ["LCM_REAL_HERMES_SRC"]).resolve()
    assert _module_file(src, "agent.context_engine"), "LCM_REAL_HERMES_SRC must be a Hermes source tree"
    # A host module named like one of LCM-X's own (tools) is LCM-X's, as the payload build reads it.
    sites = collect_host_imports(REPO_ROOT, HERMES_ROOTS | (_top_level_modules(src) - _top_level_modules(REPO_ROOT)))
    assert sites, "found no Hermes import in LCM-X"
    problems = unresolved(src, sites)
    assert not problems, "Hermes imports that do not resolve on this host:\n" + "\n".join(problems)


def _moved(monkeypatch, name):
    """The module that holds ``name`` in the host under test, with the other home of it taken away."""
    src = Path(os.environ["LCM_REAL_HERMES_SRC"]).resolve()
    group = next(group for group in ALTERNATIVES if group[0][1] == name)
    home = next(module for module, name in group if resolve(src, module, name) is None)
    try:
        found = importlib.import_module(home)
    except ImportError as exc:
        pytest.skip(f"this Python lacks a library that {home} needs: {exc}")
    assert Path(found.__file__).resolve() == _module_file(src, home)
    for other, _ in group:
        if other != home:
            monkeypatch.setitem(sys.modules, other, None)
    return found


@pytest.mark.skipif(not os.environ.get("LCM_REAL_HERMES_SRC"), reason="LCM_REAL_HERMES_SRC is not set")
def test_the_picture_price_comes_from_the_home_this_host_has(monkeypatch):
    from hermes_lcm import tokens

    home = _moved(monkeypatch, "current_image_token_cost")
    assert tokens.image_token_cost() == home.current_image_token_cost()
    monkeypatch.setattr(home, "current_image_token_cost", lambda: 4321)
    assert tokens.image_token_cost() == 4321


@pytest.mark.skipif(not os.environ.get("LCM_REAL_HERMES_SRC"), reason="LCM_REAL_HERMES_SRC is not set")
def test_the_post_tool_reanchor_is_read_from_the_home_this_host_has(monkeypatch):
    from hermes_lcm.compaction import _host_has_post_tool_reanchor

    home = _moved(monkeypatch, "compress_after_tool_results")
    try:
        _host_has_post_tool_reanchor.cache_clear()
        assert _host_has_post_tool_reanchor() is True  # every pinned host has it
        monkeypatch.setattr(home, "compress_after_tool_results", lambda messages: None)
        _host_has_post_tool_reanchor.cache_clear()
        assert _host_has_post_tool_reanchor() is False
    finally:
        _host_has_post_tool_reanchor.cache_clear()


def test_every_table_entry_is_an_import_lcm_x_makes():
    imported = {(module, name) for _, module, name in collect_host_imports(REPO_ROOT, HERMES_ROOTS)}
    stale = {key for group in ALTERNATIVES for key in group} | set(OPTIONAL)
    assert not stale - imported, f"table entries LCM-X no longer imports: {sorted(stale - imported)}"


@pytest.fixture
def fake_host(tmp_path):
    host = tmp_path / "host"
    for rel, text in {
        "agent/__init__.py": "",
        "agent/old.py": "def moved(): pass\nVALUE: int = 1\n",
        "agent/sub.py": "",
        "agent/guarded.py": ("try:\n    from x import y as alias\nexcept ImportError:\n    pass\n"
                             "if TYPE_CHECKING:\n    from z import hidden\n"
                             "def __getattr__(name):\n    return name\n"),
        "session_rules/__init__.py": "",
        "session_rules/turns.py": "def split(): pass\n",
    }.items():
        (host / rel).parent.mkdir(parents=True, exist_ok=True)
        (host / rel).write_text(text)
    return host


def test_resolve_reads_the_host_tree_statically(fake_host):
    assert resolve(fake_host, "agent.old", "moved") is None
    assert resolve(fake_host, "agent.old", "VALUE") is None
    assert resolve(fake_host, "agent", "sub") is None  # a submodule
    assert resolve(fake_host, "agent.guarded", "alias") is None  # bound in a top-level try
    assert resolve(fake_host, "agent.old", "") is None
    assert resolve(fake_host, "agent.old", "gone") == "host module agent.old does not define gone"
    assert resolve(fake_host, "agent.guarded", "hidden") == "host module agent.guarded does not define hidden"
    assert resolve(fake_host, "agent.guarded", "anything")  # module __getattr__ does not count
    assert resolve(fake_host, "agent.absent", "moved") == "host has no module agent.absent"


def test_unresolved_applies_groups_and_optional_entries(fake_host):
    old, new = ("agent.old", "split"), ("session_rules.turns", "split")
    group = ((new, old),)
    sites = [("engine.py:1", *new), ("engine.py:2", *old), ("engine.py:3", "agent.old", "moved")]
    assert unresolved(fake_host, sites, group, {}) == []  # one member resolves
    assert unresolved(fake_host, sites[1:], group, {}) == [  # the resolving home is not one LCM-X imports
        "engine.py:2: host module agent.old does not define split, and no other home of it resolves"]
    gone = [("engine.py:2", *old), ("engine.py:4", "agent.gone", "split")]
    assert unresolved(fake_host, gone, ((old, ("agent.gone", "split")),), {}) == [  # no member resolves
        "engine.py:2: host module agent.old does not define split, and no other home of it resolves",
        "engine.py:4: host has no module agent.gone, and no other home of it resolves"]
    missing = [("tokens.py:9", "agent.old", "gone")]
    assert unresolved(fake_host, missing, (), {}) == ["tokens.py:9: host module agent.old does not define gone"]
    assert unresolved(fake_host, missing, (), {("agent.old", "gone"): "older hosts"}) == []


def test_only_a_host_without_the_setting_has_retired_rotation(tmp_path):
    """The rotation cases run unless the host's own default settings say that the mode is gone."""
    settings = tmp_path / "hermes_cli/config_defaults.py"
    settings.parent.mkdir()
    for text, retired in (
        (None, False),  # no such file: an unknown layout
        ("DEFAULT_CONFIG: dict = {'compression': {'enabled': True, 'in_place': True}}\n", False),
        ("DEFAULT_CONFIG: dict = {'compression': {'enabled': True}}\n", True),
        ("DEFAULT_CONFIG: dict = {'agent': {}}\n", False),
        ("DEFAULT_CONFIG = load()\n", False),
    ):
        if text is not None:
            settings.write_text(text)
        retired_rotation.cache_clear()
        assert retired_rotation(str(tmp_path)) is retired, text
    retired_rotation.cache_clear()


def test_collect_reads_production_code_only(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_text("from agent.old import moved\n")
    (tmp_path / "agent").mkdir()  # the unit-CI host stub sits in the checkout
    (tmp_path / "agent/__init__.py").write_text("")
    (tmp_path / "engine.py").write_text(
        "import json\nfrom agent.old import moved, VALUE\nfrom tools import local\n"
        "def f():\n    import importlib\n    importlib.import_module('agent.sub')\n")
    assert collect_host_imports(tmp_path, {"agent"}) == [
        ("engine.py:2", "agent.old", "moved"), ("engine.py:2", "agent.old", "VALUE"), ("engine.py:6", "agent.sub", "")]


def test_names_read_off_import_module_are_checked(fake_host, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uid.py").write_text(
        "from importlib import import_module\ndef f():\n    a = import_module('agent.old').moved\n"
        "    b = getattr(import_module('agent.old'), 'gone', None)\n    c = import_module('agent.sub')\n")
    sites = sorted(collect_host_imports(repo, {"agent"}))
    assert sites == [("uid.py:3", "agent.old", "moved"), ("uid.py:4", "agent.old", "gone"), ("uid.py:5", "agent.sub", "")]
    assert unresolved(fake_host, sites, (), {}) == ["uid.py:4: host module agent.old does not define gone"]
