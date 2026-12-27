"""Moved to ``voxweave_voices.voicelib_transitions`` (packages/voices).

This path keeps working, and it is that very module object, not a copy of its
names: what a test or a caller patches here is patched there.
"""

import sys
from typing import TYPE_CHECKING

from voxweave_voices import voicelib_transitions as _moved

# Tells the package where voxweave.conf puts the library.
from voxweave import voicelib_schema as _schema  # noqa: F401

if TYPE_CHECKING:
    from voxweave_voices.voicelib_transitions import *  # noqa: F403

sys.modules[__name__] = _moved
