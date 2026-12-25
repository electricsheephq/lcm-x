"""#2989: the forms in which Hermes shows a message with pictures or sound later, made by Hermes' own functions and compared
with LCM-X's copy. A host that changes a form turns this red.

Runs only when a real Hermes runtime is available (the rule of ``test_real_plugin_manager_compaction.py``).
"""
from __future__ import annotations

import json
import subprocess
import textwrap

import pytest

from hermes_lcm.identity_anchor import _host_media_forms
from hermes_lcm.message_content import normalize_content_value
from tests.test_real_host_bypass_cooldown_wire import HERMES

pytestmark = [pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available"), pytest.mark.issue(2989)]

_PROBE = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    try:
        from session_rules.turns import _durable_content
        from agent.image_routing import build_native_content_parts
        from tui_gateway.session_history import _build_persist_user_message
    except ImportError as error:
        print(json.dumps({"missing": str(error)})); raise SystemExit
    folder = Path(sys.argv[1]); out = []
    for words, names in (("look", ["a.png"]), ("look at\\nthese", ["a.png", "b c.png"]), ("", ["a.png"])):
        paths = []
        for name in names:
            (folder / name).write_bytes(b"\\x89PNG\\r\\n\\x1a\\n" + name.encode() * 50); paths.append(str(folder / name))
        parts, skipped = build_native_content_parts(words, paths)
        assert not skipped
        later = [_durable_content(parts)]
        try:
            desktop = _build_persist_user_message(words, paths, parts)
            later += [desktop, _durable_content(desktop)]
            out.append([desktop, [_durable_content(desktop)]])  # without a compaction LCM-X gets this form first
        except NameError as error:  # a Hermes that forgot this import cannot make the desktop's form: there is none to know
            if str(error) != "name 'Path' is not defined":
                raise
        out.append([parts, later])
    first = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD", "detail": "high"}},
             {"type": "text", "text": "look\\n\\n[Image attached at: /m/a.png]"}]
    address, _ = build_native_content_parts("look", [], ["https://m.example/a.png"])
    out += [[first, [_durable_content(first)]], [address, [_durable_content(address)]]]
    try:
        from agent.media_input import build_native_media_parts
    except ImportError:  # a Hermes that takes no sound (1.0.3): there is no such message
        build_native_media_parts = None
    if build_native_media_parts:
        import wave
        with wave.open(str(folder / "a.wav"), "wb") as clip:
            clip.setnchannels(1); clip.setsampwidth(2); clip.setframerate(8000); clip.writeframes(b"\\0\\0" * 8000)
        sound, skipped = build_native_media_parts("listen", [str(folder / "a.png")], audio_paths=[str(folder / "a.wav")])
        assert not skipped and any(part["type"] == "input_audio" for part in sound), (sound, skipped)
        out.append([sound, [_durable_content(sound)]])
    print(json.dumps({"forms": out}))
    """
)


def test_every_later_form_is_known(tmp_path):
    python, src = HERMES
    completed = subprocess.run(
        [python, "-c", _PROBE, str(tmp_path)], cwd=src or None, capture_output=True, text=True, timeout=300, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    if "missing" in result:
        pytest.skip(f"this Hermes has no such function: {result['missing']}")
    for parts, later in result["forms"]:
        known = [normalize_content_value(form) for form in _host_media_forms(normalize_content_value(parts))]
        assert [normalize_content_value(form) for form in later if normalize_content_value(form) not in known] == []


def test_hermes_hands_a_picture_message_back_without_the_memory_text(tmp_path):
    """What a memory added stands in Hermes' tags. The stand-in of ``test_issue_2989_picture_message_once`` cuts it as Hermes does."""
    from tests.test_issue_2989_picture_message_once import MEMORY, _sanitize, saved

    python, src = HERMES
    text = saved("look", 1) + "\n" + MEMORY
    completed = subprocess.run(
        [python, "-c", "import json, sys\ntry:\n    from session_rules.turns import sanitize_context as cut\n"
         "except ImportError as error:\n    print(json.dumps({'missing': str(error)})); raise SystemExit\n"
         "print(json.dumps(cut(sys.argv[1])))", text],
        cwd=src or None, capture_output=True, text=True, timeout=300, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    if isinstance(result, dict):
        pytest.skip(f"this Hermes has no such function: {result['missing']}")
    assert result == _sanitize(text) and result.strip() == saved("look", 1)


_JOIN_PROBE = textwrap.dedent(
    """
    import json, sys
    try:
        from session_rules.turns import repair_message_sequence
    except ImportError:  # its older place; a Hermes that has it in neither turns this red
        from agent.agent_runtime_helpers import repair_message_sequence
    lists = json.loads(sys.argv[1])
    for messages in lists:
        repair_message_sequence(None, messages)
    print(json.dumps([[{"role": m["role"], "content": m["content"]} for m in messages] for messages in lists]))
    """
)


def test_hermes_joins_no_message_to_the_parts_of_a_picture(tmp_path):
    """Two messages of the person without an answer between them. Behind a picture's parts the second one stays a message of
    its own, so a text part more in that place is never the person's. Behind the saved text it is joined with a blank line,
    and LCM-X stores its words. The function is there in 1.0.3, 1.0.5, 1.0.7, 1.0.8 and 1.1.0; without it this test fails."""
    from tests.test_issue_2989_picture_message_once import OPENING, asked, opened, row, saved, stored, turn

    python, src = HERMES
    new, parts = "and the dog?", asked("look", 1, pictures=[]) + [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]
    lists = [[*OPENING, row(3, first), row(5, new)] for first in (parts, saved("look", 1))]
    completed = subprocess.run(
        [python, "-c", _JOIN_PROBE, json.dumps(lists)], cwd=src or None, capture_output=True, text=True, timeout=300, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    behind_parts, behind_text = json.loads(completed.stdout.strip().splitlines()[-1])
    assert [message["content"] for message in behind_parts[2:]] == [parts, new]
    assert [message["content"] for message in behind_text[2:]] == [f"{saved('look', 1)}\n\n{new}"]
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, parts))
        turn(engine, OPENING, row(3, behind_text[2]["content"]), row(6, "a dog", "assistant"))
        assert sum(new in content for content in stored(engine)) == 1
