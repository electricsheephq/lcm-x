"""Search by meaning for everyone: the printed command runs as it stands, and the agent mentions it once per store."""

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import pytest

from hermes_lcm import config as config_module
from hermes_lcm import embedding_maintenance as maintenance
from hermes_lcm import embedding_provider, tools
from hermes_lcm.command_doctor import collect_doctor, render_doctor
from hermes_lcm.config import LCMConfig, companion_command, companion_enable_command
from hermes_lcm.diagnostics import doctor_guidance_for_check
from hermes_lcm.engine import LCMEngine

ROOT = Path(__file__).resolve().parents[1]
COMMIT = config_module.LOCAL_EMBEDDINGS_COMPANION_COMMIT
FOLDER = "companions/hermes-lcm-x-local-embeddings"
INSTALL = f"plugins install electricsheephq/lcm-x/{FOLDER} --ref {COMMIT} --enable"
COMPANION_SHA256 = "ab13bb4b39670c5e206c8e98f9632f3cba3cbfb5934bec3028b3005add8df7d0"
WHAT_TO_DO = (
    f"The files in {FOLDER} are not the ones that the printed command installs (commit {COMMIT}). If you changed "
    "them on purpose: 1. commit that change first; 2. in a second commit, set LOCAL_EMBEDDINGS_COMPANION_COMMIT in "
    "config.py to the full SHA of the first commit, replace the old SHA in the files that "
    "test_every_text_names_the_same_commit lists, and set COMPANION_SHA256 here to the value below; 3. merge with a "
    "merge commit, so that the first commit stays reachable on GitHub."
)


def _checksum(files: dict[str, bytes]) -> str:
    whole = hashlib.sha256()
    for name in sorted(files):
        whole.update(f"{name}\0{len(files[name])}\0".encode() + files[name])
    return whole.hexdigest()


def test_the_printed_commit_holds_the_companion_of_this_tree():
    here = {path.name: path.read_bytes().replace(b"\r\n", b"\n") for path in (ROOT / FOLDER).iterdir() if path.is_file()}
    assert set(here) == {"README.md", "__init__.py", "plugin.yaml"}
    assert _checksum(here) == COMPANION_SHA256, f"{WHAT_TO_DO} New value: {_checksum(here)}"
    # Where the history is at hand, look at the commit itself; an archive or a shallow clone has only the checksum.
    known = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{COMMIT}^{{commit}}"], capture_output=True)
    if known.returncode == 0:
        there = {name: subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT}:{FOLDER}/{name}"],
                                      check=True, capture_output=True).stdout for name in here}
        assert _checksum(there) == COMPANION_SHA256, WHAT_TO_DO


@pytest.mark.parametrize("name", [
    "requirements-semantic.txt", "docs/embeddings-setup.md", "scripts/payload/README.md.tmpl",
    "scripts/install.sh", "scripts/install.ps1",
])
def test_every_text_names_the_same_commit(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert COMMIT in text
    assert "40-character-SHA" not in text and "LCM_X_REF=<" not in text


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Hermes' usual place for this user, with nothing in it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    return root


def test_the_command_names_only_what_plain_hermes_would_miss(home, tmp_path, monkeypatch):
    assert companion_command() == f"hermes {INSTALL}"
    (home / "active_profile").write_text("work\n")  # `hermes profile use work`: plain `hermes` now means work
    assert companion_command() == f"hermes -p default {INSTALL}"
    monkeypatch.setenv("HERMES_HOME", str(home / "profiles" / "work"))
    assert companion_command() == f"hermes -p work {INSTALL}"
    elsewhere = tmp_path / "other place"
    monkeypatch.setenv("HERMES_HOME", str(elsewhere))
    assert companion_command() == f"HERMES_HOME={shlex.quote(str(elsewhere))} hermes -p default {INSTALL}"


def test_a_companion_that_is_there_only_needs_enabling(home):
    (home / FOLDER.replace("companions", "plugins")).mkdir(parents=True)
    assert companion_command() == companion_enable_command()


def test_the_windows_command_uses_powershell_and_the_windows_place(home, tmp_path, monkeypatch):
    class Windows:
        name = "nt"

        def __getattr__(self, item):
            return getattr(real, item)

    real = config_module.os
    monkeypatch.setattr(config_module, "os", Windows())
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "Local" / "hermes"))
    assert companion_command() == f"hermes {INSTALL}"
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert companion_command() == f"$env:HERMES_HOME='{home}'; hermes -p 'default' {INSTALL}"


@pytest.fixture
def no_package(monkeypatch):
    real = embedding_provider.importlib.util.find_spec
    monkeypatch.setattr(embedding_provider.importlib.util, "find_spec",
                        lambda name, *a: None if name == "fastembed" else real(name, *a))
    monkeypatch.setattr(maintenance, "_COMPANION_HINTS", {})
    monkeypatch.setattr(tools, "effective_cpus", lambda: 8)
    monkeypatch.setattr(maintenance, "effective_cpus", lambda: 8)


@pytest.fixture
def open_chat(tmp_path):
    made = []

    def open_one(platform="cli", **settings):
        """A new process: nothing remembered but what the store holds."""
        maintenance._COMPANION_HINTS.clear()
        engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), **settings), hermes_home=str(tmp_path))
        made.append(engine)
        engine.on_session_start(f"chat-{len(made)}", platform=platform, context_length=200_000)
        return engine

    yield open_one
    for engine in made:
        engine.shutdown()


def _recall(engine, query="harbour", **kwargs):
    return json.loads(engine.handle_tool_call("lcm_recall", {"query": query}, **kwargs))


def _turn(engine, words="We moved the boat to the harbour."):
    engine.ingest([{"role": "user", "content": words}, {"role": "assistant", "content": "Noted."}])


def test_the_agent_gets_the_command_once_per_store(home, no_package, open_chat):
    engine = open_chat()
    _turn(engine)
    before = engine._store._conn.total_changes
    first = _recall(engine)
    assert engine._store._conn.total_changes == before, "a read must not write"
    assert first["degraded"] and first["hits"]
    assert f"`hermes {INSTALL}`" in first["setup_hint"]
    assert "Do not run it yourself" in first["setup_hint"] and "restart Hermes" in first["setup_hint"]
    assert "120 MB" in first["setup_hint"] and "English only" in first["setup_hint"]
    assert "setup_hint" not in _recall(engine)
    _turn(engine, "And then we had lunch.")

    later = open_chat()  # command-line users start a process per chat
    assert "setup_hint" not in _recall(later)
    assert later._store.read_metadata_json(maintenance._COMPANION_HINT_KEY) is True


def test_a_chat_that_ends_before_its_next_turn_gives_the_hint_again(home, no_package, open_chat):
    first = open_chat()
    _turn(first)
    assert "setup_hint" in _recall(first)
    assert "setup_hint" in _recall(open_chat())


@pytest.mark.parametrize("case", ["switched off", "two processors", "still loading", "another provider"])
def test_no_hint_where_the_command_would_not_help(case, home, no_package, open_chat, monkeypatch):
    settings = {}
    if case == "switched off":
        settings = {"embeddings_enabled": False}
    elif case == "two processors":
        monkeypatch.setattr(maintenance, "effective_cpus", lambda: 2)
    elif case == "still loading":
        monkeypatch.setattr(tools, "probe_provider_availability", lambda config: {"available": True, "provider": "fastembed"})
        monkeypatch.setattr(maintenance, "probe_provider_availability", lambda config: {"available": True})
    else:
        settings = {"embeddings_enabled": True, "embedding_provider": "voyage", "embedding_model": "voyage-3"}
    engine = open_chat(**settings)
    _turn(engine)
    answer = _recall(engine)
    assert "setup_hint" not in answer
    assert answer["degraded"], "the state this case needs"
    if case == "still loading":
        assert "preparing" in answer["degraded_reason"]


@pytest.mark.parametrize("query, hint", [
    ("Где стоит лодка?", False), ("船在哪里？", False), ("เรืออยู่ที่ไหน", False), ("where is 船", True),
    ("Où est le château près de la forêt ?", True), ("2026-12-25", True),
])
def test_no_hint_for_a_question_the_english_model_cannot_read(query, hint, home, no_package, open_chat):
    engine = open_chat()
    _turn(engine)
    assert ("setup_hint" in _recall(engine, query)) is hint
    assert ("setup_hint" in _recall(engine)) is not hint, "a question left out must not use the hint up"


@pytest.mark.parametrize("query", ["harbour", "Где стоит лодка?"])
def test_the_hint_fits_the_model_that_the_person_chose(query, home, no_package, open_chat):
    chosen = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    engine = open_chat(embeddings_enabled=True, embedding_provider="fastembed", embedding_model=chosen)
    _turn(engine)
    hint = _recall(engine, query)["setup_hint"]
    assert "English" not in hint and "120 MB" not in hint
    assert chosen in hint and f"`hermes {INSTALL}`" in hint and "Do not run it yourself" in hint


def test_naming_the_shipped_model_changes_nothing_in_the_hint(home, no_package, open_chat):
    engine = open_chat(embeddings_enabled=True, embedding_provider="fastembed", embedding_model="BAAI/bge-small-en-v1.5")
    _turn(engine)
    assert "setup_hint" not in _recall(engine, "Где стоит лодка?")
    assert "English only" in _recall(engine)["setup_hint"]


@pytest.mark.parametrize("platform", ["cron", "subagent"])
def test_no_hint_where_nobody_listens(platform, home, no_package, open_chat):
    engine = open_chat(platform)
    _turn(engine)
    assert "setup_hint" not in _recall(engine)
    assert not maintenance._COMPANION_HINTS


def test_the_plugins_own_recall_does_not_use_the_hint_up(home, no_package, open_chat):
    engine = open_chat()
    _turn(engine)
    assert "setup_hint" not in _recall(engine, summary_event_time=False)
    assert "setup_hint" in _recall(engine)


def test_no_shown_text_holds_a_placeholder(home, no_package, open_chat):
    engine = open_chat()
    probe = embedding_provider.probe_provider_availability(engine._config)
    guidance = doctor_guidance_for_check(
        {"check": "embedding_provider_health", "status": "warn", "detail": {"available": False}})["operator_action"]
    doctor = render_doctor(collect_doctor(engine))
    assert f"embedding_install_command: hermes {INSTALL}\n" in doctor + "\n"
    for text in (probe["detail"], guidance, doctor):
        assert f"hermes {INSTALL}" in text
        assert "<LCM" not in text and "40-character" not in text
    assert "`/lcm" not in guidance and "LCM_EMBEDDINGS_ENABLED=true" not in guidance


def test_the_doctor_says_that_a_small_host_needs_a_setting_too(home):
    check = {"check": "embedding_provider_health", "status": "warn", "detail": {"available": False, "cpu_limited": True}}
    action = doctor_guidance_for_check(check)["operator_action"]
    assert f"hermes {INSTALL}" in action and "set LCM_EMBEDDINGS_ENABLED=true" in action


@pytest.mark.parametrize("detail", [
    {"available": True, "readiness": "model: preparing; coverage: 0/1 summaries"},
    {"available": True, "readiness": "model: present; coverage: unavailable (x)"},
    {"available": True, "reason": "summary catch-up stalled"},
    {"available": True, "cpu_limited": True, "readiness": "model: preparing; coverage: 0/1 summaries"},
    {"available": False},
])
def test_the_doctor_names_itself_and_not_the_slash_command(detail, home):
    check = {"check": "embedding_provider_health", "status": "warn", "detail": detail}
    action = doctor_guidance_for_check(check)["operator_action"]
    assert "/lcm doctor" not in action and "call lcm_doctor again" in action


@pytest.mark.parametrize("slash", [False, True])
def test_the_start_warning_names_lcm_only_where_it_is_on(slash, home, no_package, monkeypatch, caplog):
    from tests.test_issue_674_startup_embedding_warning import _plugin

    monkeypatch.setenv("LCM_ENABLE_SLASH_COMMAND", "true" if slash else "false")
    monkeypatch.setattr(_plugin.logger, "propagate", True)
    with caplog.at_level("WARNING"):
        _plugin._warn_if_embedding_provider_unavailable(LCMConfig())
    said = caplog.records[-1].getMessage()
    assert f"hermes {INSTALL}" in said
    assert ("/lcm doctor" in said) is slash and ("lcm_doctor" in said) is not slash
