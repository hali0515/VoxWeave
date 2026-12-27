"""The library's file format across versions (the three rules in the README).

``data/library-v1`` was written by VoxWeave 0.20.0, before this package was split
out of it. Never regenerate it: when the format changes, add a ``library-v2`` next
to it and keep reading both.
"""

from __future__ import annotations

import json
import shutil
from itertools import count
from pathlib import Path

import pytest

from voxweave_voices import voicelibrary, voicematch
from voxweave_voices.voicebase import Phase2DataError

SAMPLE = Path(__file__).parent / "data" / "library-v1"
ANN, BOB, ZOE = (f"v{n:012x}" for n in (1, 2, 3))
DIM = 16


def _provenance(model: str) -> dict[str, object]:
    return {
        "diarization_model": "example/diarizer",
        "embedding_lane": "decoupled",
        "embedding_model": model,
        "embedding_checkpoint": "e" * 64,
        "embedding_dim": DIM,
        "embedding_recipe": "centroid-v1",
        "audio": {"separated": False, "normalized": False, "sample_rate": 16000},
        "torch_version": "test",
    }


GENERAL = _provenance("redimnet2-b6-vb2-vox2-cnc2-lm")
ANIME = _provenance("anime-va-ecapa-gn")


def _toward(first: int, second: int) -> list[float]:
    """A unit vector whose numbers are the same on every machine."""
    vector = [0.0] * DIM
    vector[first], vector[second] = 0.8, 0.6
    return vector


def _axis(index: int) -> list[float]:
    vector = [0.0] * DIM
    vector[index] = 1.0
    return vector


def _write_sample(root: Path, lib=voicelibrary) -> None:
    """Every kind of change once: enroll, enroll again, second space, rename, forget."""
    identities, exemplars = count(1), count(1)

    def change(name, make):
        with lib.library_lock(root, exclusive=True, create_parents=True):
            state = (
                lib.read_state(root)
                if name is None
                else lib.read_state(root, spaces=[name])
            )
            lib.commit(state, make(state))

    def enroll(provenance, scope, number, entries):
        change(
            lib.space_identity(provenance)[0],
            lambda state: lib.enroll_entries(
                state,
                provenance=provenance,
                scope=scope,
                source=lib.EpisodeSource(
                    media_path=f"/media/show/ep{number:02d}.mkv",
                    media_fingerprint=f"{number:064x}",
                    capture_id=f"c{number:032x}",
                    turns_digest=f"{number + 100:064x}",
                    episode=f"ep{number:02d}",
                ),
                entries=[lib.EnrollEntry(*entry) for entry in entries],
                at=f"2026-09-23T{number:02d}:00:00Z",
                identity_id_factory=lambda: f"v{next(identities):012x}",
                exemplar_id_factory=lambda: f"x{next(exemplars):08x}",
            )[0],
        )

    enroll(
        GENERAL,
        "Show A",
        1,
        [
            (None, "Ann", "SPEAKER_00", _axis(0)),
            (None, "Bob", "SPEAKER_01", _axis(4)),
            (None, "Zoë", "SPEAKER_02", _axis(8)),
        ],
    )
    enroll(GENERAL, "Show B", 2, [(ANN, "Ann", "SPEAKER_00", _toward(0, 1))])
    enroll(ANIME, "Show A", 3, [(ZOE, "Zoë", "SPEAKER_01", _toward(8, 9))])
    change(
        None,
        lambda state: lib.rename_identity(
            state, ANN, "Anna", at="2026-09-23T04:00:00Z"
        ),
    )
    change(
        None,
        lambda state: lib.forget_identity(state, BOB, at="2026-09-23T05:00:00Z")[0],
    )


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != voicelibrary.LOCK_NAME
    }


def _edit(path: Path, **fields: object) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


@pytest.fixture
def library(tmp_path: Path) -> Path:
    return Path(shutil.copytree(SAMPLE, tmp_path / "library"))


def _read(root: Path):
    with voicelibrary.library_lock(root, exclusive=False):
        return voicelibrary.read_state(root)


def _rename(root: Path) -> None:
    # Like `voxweave voices rename`, which reads no space file at all.
    with voicelibrary.library_lock(root, exclusive=True):
        state = voicelibrary.read_state(root, spaces=[])
        voicelibrary.commit(state, voicelibrary.rename_identity(state, ANN, "Annie"))


def _forget(root: Path) -> None:
    with voicelibrary.library_lock(root, exclusive=True):
        state = voicelibrary.read_state(root)
        voicelibrary.commit(state, voicelibrary.forget_identity(state, ANN)[0])


def _enroll(root: Path) -> None:
    with voicelibrary.library_lock(root, exclusive=True):
        name, _ = voicelibrary.space_identity(GENERAL)
        state = voicelibrary.read_state(root, spaces=[name])
        change, _ = voicelibrary.enroll_entries(
            state,
            provenance=GENERAL,
            scope="Show C",
            source=voicelibrary.EpisodeSource(
                None, "9" * 64, "c" + "9" * 32, None, "ep09"
            ),
            entries=[voicelibrary.EnrollEntry(None, "Cy", "SPEAKER_00", _axis(12))],
        )
        voicelibrary.commit(state, change)


OPERATIONS = [_read, _rename, _forget, _enroll]


def test_the_same_changes_still_write_the_same_bytes(tmp_path):
    root = tmp_path / "library"
    _write_sample(root)
    assert _files(root) == _files(SAMPLE)


def test_an_old_library_is_read_and_matched(library):
    state = _read(library)
    names = {
        key: value["display_name"]
        for key, value in state.identities["identities"].items()
    }
    assert names == {ANN: "Anna", ZOE: "Zoë"}
    assert BOB in state.identities["forgotten"]
    assert set(state.spaces) == {
        voicelibrary.space_identity(GENERAL)[0],
        voicelibrary.space_identity(ANIME)[0],
    }
    space = state.spaces[voicelibrary.space_identity(GENERAL)[0]]
    vectors = {
        key: [exemplar["vector"] for exemplar in exemplars]
        for key, exemplars in space["exemplars"].items()
    }
    assert vectors == {ANN: [_axis(0), _toward(0, 1)], ZOE: [_axis(8)]}
    assert voicematch.threshold_defaults(space["space"]["provenance"]) == (0.45, 0.05)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_an_old_library_can_be_changed(library, operation):
    operation(library)
    assert _read(library).identities["version"] == 1


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("spaces_too", [True, False], ids=["both files", "cut short"])
def test_a_newer_format_is_refused_untouched(library, operation, spaces_too):
    """Rule 1. "Cut short": only identities.json, written first, got the new version."""
    _edit(library / "identities.json", version=2)
    if spaces_too:
        for path in (library / "spaces").glob("*.json"):
            _edit(path, version=2)
    before = _files(library)
    with pytest.raises(Phase2DataError, match="integer 1"):
        operation(library)
    assert _files(library) == before


def test_why_identities_json_must_carry_the_new_version(library):
    """Rule 1. With only the space files raised, a rename goes through."""
    for path in (library / "spaces").glob("*.json"):
        _edit(path, version=2)
    for operation in (_read, _forget, _enroll):
        with pytest.raises(Phase2DataError):
            operation(library)
    before = _files(library)
    _rename(library)
    after = _files(library)
    assert {name for name in after if after[name] != before[name]} == {
        "identities.json",
        "history.jsonl",
    }


def test_why_a_new_kind_of_personal_data_needs_a_new_version(library):
    """Rule 2. Under version 1 forget cannot know the file and leaves it behind."""
    clip = library / "clips" / f"{ANN}.ogg"
    clip.parent.mkdir()
    clip.write_bytes(b"sound")
    _forget(library)
    assert clip.exists()
    assert ANN not in _read(library).identities["identities"]


def test_fields_a_later_version_one_added_survive_a_change(library):
    path = library / "identities.json"
    document = json.loads(path.read_text())
    document["later"] = {"k": 1}
    document["identities"][ANN]["later"] = "kept"
    path.write_text(json.dumps(document))
    _rename(library)
    changed = json.loads(path.read_text())
    assert changed["later"] == {"k": 1}
    assert changed["identities"][ANN]["later"] == "kept"
    assert changed["identities"][ANN]["display_name"] == "Annie"
