"""Moved to ``voxweave_voices.voicebase`` (packages/voices).

This path keeps working, and it is that very module object, not a copy of its
names: what a test or a caller patches here is patched there.
"""

import sys
from typing import TYPE_CHECKING

from voxweave_voices import voicebase as _moved

if TYPE_CHECKING:
    from voxweave_voices.voicebase import *  # noqa: F403

sys.modules[__name__] = _moved
