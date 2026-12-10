"""Orbit's update lock (ORB-502).

An Orbit agent runs the runtime commit Orbit pinned; it moves only when Orbit bumps the pin. Orbit sets
``HERMES_UPDATE_LOCKED`` in the gateway and dashboard units (the agent's terminal inherits it), and while it is
non-empty every self-update path refuses with :data:`LOCKED_MESSAGE` before touching the checkout, and the
passive update check is skipped (no banner, no network).
"""
from __future__ import annotations

import os

LOCKED_ENV = "HERMES_UPDATE_LOCKED"
# Shown verbatim on every refusal: it names neither the runtime nor its upstream.
LOCKED_MESSAGE = "This agent's version is managed by Orbit; it updates when Orbit updates it."
# Refused-by-contract, the exit code the other update admission refusals use.
LOCKED_EXIT = 2


def update_locked() -> bool:
    return bool(os.environ.get(LOCKED_ENV, "").strip())
