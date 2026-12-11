import json
import os

import pytest

from bench.instruments.quick_card import run, scenario


@pytest.mark.parametrize(("mode", "env", "boundary"), [
    (None, None, False), (None, None, True), ("shadow-keep", "shadow", True), ("shadow-fresh", "shadow", False),
    ("on-keep", "on", False), ("on-fresh", "on", False),
])
def test_screenshot_smoke(monkeypatch, tmp_path, mode, env, boundary):
    out = tmp_path / "card"
    host_turn, restart_view = run.host_turn, scenario.restart_view
    returned_uids = []

    def observe_turn(engine, pre, post, kit):
        assert os.getenv("LCM_HOST_MESSAGE_UID") == env
        assert all(("message_uid" in row) == bool(mode) for row in post if not engine._lcm_generated_marker(row))
        turn = host_turn(engine, pre, post, kit)
        if turn["returned"] is not None:
            retained = [row.get("message_uid") for row in turn["returned"] if not engine._lcm_generated_marker(row)]
            assert set(retained) <= {row.get("message_uid") for row in pre}
            returned_uids.extend(retained)
        return turn

    def observe_restart(kit, view, **kwargs):
        rows, screenshots = restart_view(kit, view, **kwargs)
        text_calls = {item["call_id"] for item in screenshots if item["form"] == "durable text"}
        for before, after in zip(view, rows, strict=True):
            uid = before.get("message_uid")
            text = after.get("tool_call_id") in text_calls
            if text:
                assert after["content"] == f"{scenario.SCREENSHOT_CAPTION}\n[screenshot]"
            fresh = text and mode and mode.endswith("-fresh") and isinstance(before["content"], list)
            assert after.get("message_uid") == (f"{uid}-text" if fresh else uid)
        return rows, screenshots

    for name in ("HOME", "HERMES_HOME", "TMPDIR"):
        monkeypatch.setenv(name, os.environ[name])  # restore after the card sets its own run home
    monkeypatch.setattr(run, "host_turn", observe_turn)
    monkeypatch.setattr(scenario, "restart_view", observe_restart)
    argv = ["--tree", str(run.rt.REPO), "--out", str(out), "--smoke", "--config", "prep",
            "--shape", "screenshot-restart", "--leading-system"]
    run.main(argv + (["--id-mode", mode] if mode else []) + (["--in-place-boundary"] if boundary else []))
    card = json.loads((out / "card.json").read_text())
    assert "dropped_host_rows" not in card
    assert card.get("id_mode") == mode
    assert card["product_overrides"].get("LCM_HOST_MESSAGE_UID") == env
    count = card.get("in_place_boundaries", 0)
    assert count >= 1 if boundary else count == 0
    assert returned_uids and all(bool(uid) == bool(mode) for uid in returned_uids)
    line = f'Host ids · {mode or "none"}; in-place boundaries {count}'
    assert (out / "card.md").read_text().splitlines().count(line) == int(bool(mode or boundary))


@pytest.mark.parametrize("argv", [("--shape", "kit", "--id-mode", "shadow-keep"),
                                  ("--shape", "aligned", "--in-place-boundary"),
                                  ("--shape", "restart", "--drop-assistant-after-screenshot")])
def test_options_require_a_driven_path(argv, tmp_path, capsys):
    with pytest.raises(SystemExit, match="2"):
        run.main(["--tree", ".", "--config", "prep", "--out", str(tmp_path), *argv])
    assert f"{argv[2]} requires" in capsys.readouterr().err


@pytest.mark.parametrize("shape_name", tuple(scenario.SCREENSHOT_REPLAY))
def test_drop_assistant_from_restart_view(shape_name):
    kit = {"seed": 1, "start_epoch": 0}
    user, reply = next(scenario.turns(kit, 1, screenshot_turns=(1,)))
    view = [user, *reply, {"role": "user", "content": "Next"}, {"role": "assistant", "content": "Keep"}]
    options = dict(shape_name=shape_name, screenshot_turns=(1,), form="unchanged")
    baseline, forms = scenario.restart_view(kit, view, **options)
    assert baseline[:2] == view[:2] and baseline[3:] == view[3:]
    assert forms[0]["form"] == scenario.SCREENSHOT_REPLAY[shape_name]
    assert scenario.restart_view(kit, view, **options, drop_assistant_after_screenshot=True) == (
        baseline[:-3] + baseline[-2:], forms,
    )


def test_drop_assistant_card_count(monkeypatch, tmp_path):
    for name in ("HOME", "HERMES_HOME", "TMPDIR"):
        monkeypatch.setenv(name, os.environ[name])
    out = tmp_path / "card"
    run.main(["--tree", str(run.rt.REPO), "--out", str(out), "--smoke", "--config", "prep",
              "--shape", "screenshot-restart", "--screenshot-turns", "13", "--drop-assistant-after-screenshot"])
    assert json.loads((out / "card.json").read_text())["dropped_host_rows"] == 1
    assert "Dropped host rows 1" in (out / "card.md").read_text().splitlines()
