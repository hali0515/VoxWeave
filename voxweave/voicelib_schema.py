"""Moved to ``voxweave_voices.voicelib_schema`` (packages/voices).

This path keeps working, and it is that very module object, not a copy of its
names: what a test or a caller patches here is patched there.
"""

import sys
from typing import TYPE_CHECKING

from voxweave_voices import voicelib_schema as _moved

from voxweave import config as _config

if TYPE_CHECKING:
    from voxweave_voices.voicelib_schema import *  # noqa: F403

# The library package knows nothing of voxweave.conf.
_moved.configured_dir = lambda: (_config.conf_voices_dir(), _config.config_path())

sys.modules[__name__] = _moved
