"""Optional compatibility with Hugging Face ZeroGPU hardware.

QuizGen AI needs no GPU: all models are called over external APIs. A ZeroGPU Space, however, refuses to start unless at least
one function is decorated with `@spaces.GPU`. Setting the Space variable ZEROGPU_PLACEHOLDER=true registers a placeholder that
the application never calls (so it uses no GPU quota). Hosting on ZeroGPU is the Space owner's decision, so nothing happens
unless the variable is set. On any other hardware leave it unset.
"""
from __future__ import annotations

import logging
import os
from typing import Mapping

log = logging.getLogger(__name__)


def register_zerogpu_placeholder(env: Mapping[str, str] | None = None) -> bool:
    """Call before the web app starts. Returns True if the placeholder was registered."""
    env = os.environ if env is None else env
    if env.get("ZEROGPU_PLACEHOLDER", "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    try:
        import spaces  # provided by Hugging Face Spaces; not a dependency of this project
    except ImportError:
        log.warning("ZEROGPU_PLACEHOLDER is set but the 'spaces' package is not available; ignoring it.")
        return False

    @spaces.GPU(duration=1)
    def zerogpu_placeholder() -> None:  # never called
        return None

    log.info("Registered the ZeroGPU placeholder.")
    return True
