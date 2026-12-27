"""VoxWeave's side of ``packages/voices``: the old import paths and voxweave.conf."""

from __future__ import annotations

import importlib
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from voxweave import voiceembed, voicelibrary
from voxweave_voices import voicespaces

MOVED = (
    "fsio",
    "speakercluster",
    "voicebase",
    "voicelib_schema",
    "voicelib_transitions",
    "voicelibrary",
    "voicematch",
    "voicestore",
)


@pytest.mark.parametrize("name", MOVED)
def test_an_old_path_is_the_moved_module_itself(name):
    """Not a copy of its names: patching either path has to patch both."""
    old = importlib.import_module(f"voxweave.{name}")
    assert old is importlib.import_module(f"voxweave_voices.{name}")
    assert getattr(importlib.import_module("voxweave"), name) is old


@pytest.mark.parametrize(
    "name", ["voicelibrary", "voicelib_transitions", "voicelib_schema"]
)
def test_voxweave_conf_applies_whichever_module_comes_first(name, tmp_path):
    conf = tmp_path / "voxweave.conf"
    conf.write_text('[voices]\ndir = "shared"\n', encoding="utf-8")
    code = (
        f"import voxweave.{name}\n"
        "from voxweave_voices import voicelib_schema\n"
        "print(voicelib_schema.resolve_voices_dir().root)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={"VOXWEAVE_CONFIG": str(conf), "HOME": str(tmp_path)},
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.stdout.strip() == str(tmp_path / "shared")


def test_every_registered_embedder_has_matching_bars_in_the_library():
    assert voiceembed.EMBEDDERS.keys() == voicespaces.SPACES.keys()
    for name, spec in voiceembed.EMBEDDERS.items():
        bars = voicespaces.SPACES[name]
        assert (spec.name, spec.suggest, spec.margin, spec.global_suggest) == (
            bars.name,
            bars.suggest,
            bars.margin,
            bars.global_suggest,
        )
    assert voiceembed.LEGACY.name in voicespaces.ALIASES


def test_location_precedence_is_cli_env_conf_default(tmp_path, monkeypatch):
    conf = tmp_path / "conf" / "voxweave.conf"
    conf.parent.mkdir()
    conf.write_text('[voices]\ndir = "shared/voices"\n', encoding="utf-8")
    monkeypatch.setenv("VOXWEAVE_CONFIG", str(conf))
    monkeypatch.setenv("VOXWEAVE_VOICES_DIR", str(tmp_path / "env"))

    cli = voicelibrary.resolve_voices_dir(tmp_path / "cli")
    assert (cli.root, cli.source) == (tmp_path / "cli", "--voices-dir")
    env = voicelibrary.resolve_voices_dir(None)
    assert env.root == tmp_path / "env"
    assert env.source == "environment VOXWEAVE_VOICES_DIR"

    monkeypatch.delenv("VOXWEAVE_VOICES_DIR")
    configured = voicelibrary.resolve_voices_dir()
    # A relative [voices].dir is relative to the config file, not the cwd.
    assert configured.root == conf.parent / "shared" / "voices"
    assert configured.source.startswith("config [voices].dir")

    conf.write_text("", encoding="utf-8")
    fallback = voicelibrary.resolve_voices_dir()
    assert fallback.root == tmp_path / ".xdg-data" / "voxweave" / "voices"
    assert fallback.source == "built-in default ($XDG_DATA_HOME)"


def test_config_voices_key_is_known_and_type_checked(tmp_path, monkeypatch, caplog):
    from voxweave import config

    conf = tmp_path / "voxweave.conf"
    monkeypatch.setenv("VOXWEAVE_CONFIG", str(conf))
    conf.write_text("[voices]\ndir = 3\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="voxweave"):
        assert config.conf_voices_dir() is None
    assert "wrong type" in caplog.text
    assert "unknown config key" not in caplog.text
    conf.write_text('[voices]\ndir = "~/voices"\n', encoding="utf-8")
    assert config.conf_voices_dir() == Path("~/voices").expanduser()
    assert "[voices]" in config._TEMPLATE
