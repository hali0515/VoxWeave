"""What the voice library knows about embedding spaces: names and matching bars.

The one place these values are written down. The code that runs the models
(``voxweave.voiceembed``) and the configuration defaults (``voxweave.config``)
take them from here, so the package needs neither torch nor a config file.
"""

from __future__ import annotations

from dataclasses import dataclass

# Provenance value of voiceprints made by a dedicated embedder, as opposed to
# those taken out of the diarization pipeline (voicematch fingerprints it).
LANE_DECOUPLED = "decoupled"

# The two diarization pipelines whose voiceprints may sit in a legacy store, and
# the one VoxWeave runs by default (voxweave.config says why). Every module that
# needs an id binds these constants instead of repeating the string, so flipping
# the default cannot leave a stale literal behind.
COMMUNITY_DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"
LEGACY_DIARIZE_MODEL = "pyannote/speaker-diarization-3.1"
DEFAULT_DIARIZE_MODEL = COMMUNITY_DIARIZE_MODEL


@dataclass(frozen=True)
class SpaceDefaults:
    """An embedder's stable id and the matching bars of its cosine scale.

    ``name`` is recorded as ``embedding_model`` in voiceprint provenance.
    ``global_suggest`` is the stricter bar for voices enrolled under another
    scope (see voicematch.DEFAULT_GLOBAL_SUGGEST for why it must be stricter).
    """

    name: str
    suggest: float
    margin: float
    global_suggest: float


# All bars are provisional: calibrate with scripts/calibrate_voiceprints.py.
REDIMNET2_B6 = SpaceDefaults(
    name="redimnet2-b6-vb2-vox2-cnc2-lm",
    suggest=0.45,
    margin=0.05,
    global_suggest=0.60,
)
# The model card warns that same-speaker cosines run lower than other models',
# hence the lower bars.
ANIME_VA = SpaceDefaults(
    name="anime-va-ecapa-gn",
    suggest=0.35,
    margin=0.05,
    global_suggest=0.50,
)
SPACES: dict[str, SpaceDefaults] = {
    space.name: space for space in (REDIMNET2_B6, ANIME_VA)
}

AUTO = "auto"
PYANNOTE = "pyannote"
# Short names a user types; full names are accepted too.
ALIASES: dict[str, str] = {
    AUTO: AUTO,
    "redimnet2": REDIMNET2_B6.name,
    "anime-va": ANIME_VA.name,
    PYANNOTE: PYANNOTE,
}


def space_defaults(name: object) -> SpaceDefaults | None:
    """The defaults of the embedder recorded as ``embedding_model``, if known."""
    return SPACES.get(name) if isinstance(name, str) else None
