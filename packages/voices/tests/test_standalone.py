"""The package has to work where VoxWeave, torch and a config file do not exist."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import voxweave_voices
from voxweave_voices import voicelib_schema, voicelibrary, voicespaces

PACKAGE = Path(voxweave_voices.__file__).parent


def _loaded_by(modules: list[str]) -> set[str]:
    code = (
        "import sys\nbefore = set(sys.modules)\n"
        + "".join(f"import voxweave_voices.{name}\n" for name in modules)
        # Older numpy builds register Cython's own bookkeeping modules, without a spec.
        + "print(*{name.partition('.')[0] for name in set(sys.modules) - before"
        " if getattr(sys.modules[name], '__spec__', None)})\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    return set(result.stdout.split()) - set(sys.stdlib_module_names)


def test_the_modules_load_nothing_but_numpy():
    modules = sorted(path.stem for path in PACKAGE.glob("[!_]*.py"))
    assert len(modules) == 9
    assert _loaded_by(modules) == {"voxweave_voices", "numpy"}


def test_the_table_of_spaces_loads_not_even_numpy():
    # voxweave.config reads it at every start of the command line.
    assert _loaded_by(["voicespaces"]) == {"voxweave_voices"}


def test_without_an_application_no_config_file_is_consulted(tmp_path, monkeypatch):
    fallback = voicelibrary.resolve_voices_dir()
    assert fallback.root == tmp_path / ".xdg-data" / "voxweave" / "voices"
    where = tmp_path / "app.conf"
    monkeypatch.setattr(
        voicelib_schema, "configured_dir", lambda: (tmp_path / "x", where)
    )
    configured = voicelibrary.resolve_voices_dir()
    assert configured.root == tmp_path / "x"
    assert configured.source == f"config [voices].dir ({where})"


def test_short_names_lead_to_known_spaces():
    targets = set(voicespaces.ALIASES.values())
    assert targets == {*voicespaces.SPACES, voicespaces.AUTO, voicespaces.PYANNOTE}
    assert voicespaces.space_defaults("anime-va-ecapa-gn") is voicespaces.ANIME_VA
    assert voicespaces.space_defaults("unknown") is None
    assert voicespaces.space_defaults(None) is None
