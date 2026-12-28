"""Pinned, isolated git archives; no checkout or plugin registration."""
import importlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = "v0.28.0"
# Host-view cases use the newest GA. Move this with each GA; repin DEFAULT_BASELINE separately.
PREVIOUS_GA = "v0.34.2"
BASELINES = {
    "v0.26.2": "6800cf45ad05280e6cf6fa9e1ad96c62b7132646",
    "v0.27.0": "c67d7633d963a2ffd24cf90995189ee58e2f88c7",
    "v0.28.0": "709099b3a397a7893a7abae8802ebe7bf605f79e",
    "v0.31.5": "1c9ef0aed4923a07b5df2d5bba024918f79da781",
    "v0.32.0": "4d73a51d1893e60a31714605f745199ab4012509",
    "v0.32.1": "4508e0dd582a884f2eaea9a64434c7dc7b9a1c9c",
    "v0.33.0": "d18b04269cb91cc24a801ee8bc420b46e32481f9",
    "v0.34.2": "4b3751247251bf63a3a38417bd5739f2e46aee9d",
}
BASELINE_CONFIG = {"v0.26.2": "managed", "v0.27.0": "bare", "v0.28.0": "bare", "v0.31.5": "bare", "v0.32.0": "bare", "v0.32.1": "bare", "v0.33.0": "bare", "v0.34.2": "bare"}


class PrerequisiteUnavailable(RuntimeError):
    pass


def skip_or_fail(reason):
    import pytest
    if os.environ.get("CI"):
        pytest.fail(f"{reason}; CI must provide it")
    pytest.skip(reason)


def check_host():
    try:
        importlib.import_module("agent.context_engine")
    except ImportError as exc:
        raise PrerequisiteUnavailable("agent.context_engine host stub is not importable") from exc


def resolve(ref):
    result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify",
                             f"{BASELINES.get(ref, ref)}^{{commit}}"], capture_output=True, text=True)
    if result.returncode:
        raise PrerequisiteUnavailable(f"commit {ref!r} is unavailable; fetch it explicitly")
    return result.stdout.strip()


def materialize(ref, cache_dir):
    """Extract once per sha. Parallel workers (#1410) each extract into their own temp dir beside the target
    and rename it into place; a worker that loses the race drops its copy and uses the winner's tree."""
    sha = resolve(ref)
    destination = Path(cache_dir) / sha
    if not destination.exists():
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", sha], check=True, capture_output=True).stdout
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{sha}.", dir=destination.parent))
        try:
            with tarfile.open(fileobj=io.BytesIO(archive)) as source:
                source.extractall(staging, filter="data")
            try:
                os.replace(staging, destination)
            except OSError:
                if not destination.is_dir():  # not a concurrent winner: a real failure
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    return destination
