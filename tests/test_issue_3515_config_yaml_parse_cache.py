"""#3515: the profile config reader must parse an unchanged file once, not once per call.

One plugin registration reads the same ``config.yaml`` about eleven times (each setting
resolver re-reads the whole document). The reader may cache the parsed document per file
identity, but a rewritten or deleted file must never serve a stale row.
"""

import os
import pathlib

import pytest

import hermes_lcm.config as config


@pytest.fixture(params=["pyyaml", "ruamel", "line"])
def selected_loader(request, monkeypatch):
    """Each optional loader skips independently; the line-parser case always runs."""
    loader = request.param
    monkeypatch.setattr(config, "yaml", pytest.importorskip("yaml") if loader == "pyyaml" else None)
    monkeypatch.setattr(
        config, "ruamel_yaml", pytest.importorskip("ruamel.yaml") if loader == "ruamel" else None
    )
    return loader


def test_rewrite_is_not_stale(selected_loader, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("lcm:\n  context_threshold: 0.5\n")
    assert config._load_hermes_config_yaml(path)["lcm"]["context_threshold"] == 0.5
    # Same byte length, new value: a size-only signature would miss this rewrite.
    path.write_text("lcm:\n  context_threshold: 0.6\n")
    # Kernel file timestamps advance on the coarse (tick) clock: two writes in
    # one tick share mtime/ctime, and stat identity cannot separate them — the
    # same accepted assumption as the host's declaration/catalog caches (real
    # config writers rename over the file, moving ino). Pin a distinct mtime to
    # make the rewrite detectable deterministically instead of by tick luck.
    future = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(future, future))
    assert config._load_hermes_config_yaml(path)["lcm"]["context_threshold"] == 0.6


def test_deleted_file_has_no_stale_row(selected_loader, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("lcm:\n  context_threshold: 0.5\n")
    assert config._load_hermes_config_yaml(path)["lcm"]["context_threshold"] == 0.5
    path.unlink()
    assert config._load_hermes_config_yaml(path) == {}
    # Re-created with different content (a new file, possibly a new inode): fresh read.
    path.write_text("lcm:\n  context_threshold: 0.7\n")
    assert config._load_hermes_config_yaml(path)["lcm"]["context_threshold"] == 0.7


def test_repeated_read_does_not_reparse(selected_loader, tmp_path, monkeypatch):
    reads = []
    original_read_text = pathlib.Path.read_text

    def counting_read_text(self, *args, **kwargs):
        reads.append(str(self))
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", counting_read_text)
    path = tmp_path / "config.yaml"
    path.write_text("lcm:\n  context_threshold: 0.5\n")
    first = config._load_hermes_config_yaml(path)
    second = config._load_hermes_config_yaml(path)
    assert second == first
    assert reads.count(str(path)) == 1, (
        f"two reads of an unchanged file parsed {reads.count(str(path))} times (#3515)"
    )
