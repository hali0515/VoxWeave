import os
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_voice_library(tmp_path: Path) -> Iterator[None]:
    """Never read or write the developer's real voice library or its settings.

    VOXWEAVE_CONFIG matters although this package reads no config file: in one
    process with VoxWeave's own tests, voxweave.conf is connected to the library
    (``configured_dir``) and may point at the real one.

    Plain os.environ bookkeeping, not ``monkeypatch``: requesting it here would
    change the teardown order of every test that uses it.
    """
    previous = {
        name: os.environ.pop(name)
        for name in tuple(os.environ)
        if name.startswith("VOXWEAVE_") or name == "XDG_DATA_HOME"
    }
    isolated = {
        "XDG_DATA_HOME": str(tmp_path / ".xdg-data"),
        "VOXWEAVE_CONFIG": str(tmp_path / "voxweave.conf"),
    }
    os.environ.update(isolated)
    try:
        yield
    finally:
        for name in isolated:
            os.environ.pop(name, None)
        os.environ.update(previous)
