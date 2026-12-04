"""Record the install matrix against the pinned base checkout or source export."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

BASE_COMMIT = "a8b83db6e0262acfed7bb699d3175bf824f0521a"
OBSERVER = Path(__file__).with_name("test_issue_2898_install_matrix.py").resolve()
REPO = OBSERVER.parent.parent
METHOD = (
    "With the offline test environment and TMPDIR set to scratch, run "
    "python tests/record_issue_2898_install_matrix.py /path/to/clean/base-checkout "
    "> tests/fixtures/issue_2898_install_matrix_base.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    base = parser.parse_args().base.resolve(strict=True)
    for path in ("__init__.py", "command.py", "config.py", "embedding_maintenance.py",
                 "embedding_provider.py", "engine.py", "store.py"):
        expected = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:{path}"], cwd=REPO)
        if (base / path).read_bytes() != expected:
            parser.error(f"{path} differs from {BASE_COMMIT}")

    sys.path.insert(0, str(base))
    import tests.conftest  # noqa: F401  # Load the base package with the same test bootstrap.

    spec = importlib.util.spec_from_file_location("matrix_observer", OBSERVER)
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    with TemporaryDirectory(prefix="issue-2898-base-", dir=os.environ["TMPDIR"]) as root:
        records = {}
        for cell in observer.CELLS:
            cell_id = observer.cell_id(cell)
            path = Path(root) / cell_id
            path.mkdir(parents=True)
            with pytest.MonkeyPatch.context() as patch:
                records[cell_id] = observer.observe(cell, path, patch)

    print('{"base": ' + json.dumps({"commit": BASE_COMMIT, "method": METHOD}) + ',')
    print(' "records": {')
    print(",\n".join(f"  {json.dumps(cell)}: {json.dumps(result)}" for cell, result in records.items()))
    print(" }}")


if __name__ == "__main__":
    main()
