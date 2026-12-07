"""Hub-mediated MCP elicitation handler (Phase 1 of ORB-372).

Google's hosted MCP servers (Gmail, Calendar, Drive) use the MCP
``elicitation/create`` protocol message to ask the client for interactive
user approval before sensitive actions (``send_message``, ``reply``,
``forward``). When the client never answers, Google treats the silence as
"user declined" and, in Gmail's case, saves the message as a draft instead
of sending it. Jose's live Dec 1 2026 repro hit this twelve times in a row.

Upstream NousResearch runs elicitation through a local approval surface
(:mod:`tools.mcp.elicitation`'s ``ElicitationHandler._ask``). The Orbit
runtime runs headless on boxes, so the Hub needs to own the decision and
relay the user's own chat click as the approval. This module is the
narrow seam the Hub plugs into:

* :func:`register_elicitation_handler` installs a callback. The callback
  receives the elicitation payload, returns ``{"action": "accept",
  "content": {...}}`` / ``{"action": "decline", "reason": "..."}``, or
  ``None`` to fall back to the local approval surface.
* :func:`elicitation_context` lets a tool-call scope attach
  ``tool_name`` / ``tool_use_id`` / ``orbit_stamp`` to the payload without
  the elicitation handler needing to reach into MCP SDK internals.
* :class:`HubElicitationBridge` is a reference callback implementation
  that posts to the Hub endpoint, polls on ``pending``, and respects a
  30-second hard timeout — exactly the contract the parallel Hub PR on
  ORB-372 ships.

Nothing here is wired in by default; a Hub plugin (or a startup hook in
the Orbit fork's agent entry point) calls ``register_elicitation_handler``
once the agent knows its slug and session token. With no handler
registered, this module is inert and upstream behavior is preserved.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import secrets
import threading
import time
from typing import Any, Callable, Generator, Mapping, Optional

logger = logging.getLogger("tools.mcp.client")

# Handler contract. Accepts the elicitation payload, returns one of:
#   {"action": "accept", "content": {...}}  – fulfill the elicitation.
#   {"action": "decline", "reason": "..."}  – decline.
#   None                                    – unknown, fall back to the
#                                             local approval surface.
# Any other return or an exception is treated as a safe decline.
ElicitationCallback = Callable[[Mapping[str, Any]], Optional[Mapping[str, Any]]]


# ---- Registration --------------------------------------------------------

_registration_lock = threading.Lock()
_registered_handler: Optional[ElicitationCallback] = None


def register_elicitation_handler(callback: Optional[ElicitationCallback]) -> None:
    """Install ``callback`` as THE elicitation handler. ``None`` clears.

    Threadsafe. The caller owns the callback's lifetime (close any HTTP
    client, cancel background work) and clears it with
    ``register_elicitation_handler(None)`` on shutdown.
    """
    global _registered_handler
    with _registration_lock:
        _registered_handler = callback


def get_elicitation_handler() -> Optional[ElicitationCallback]:
    """Return the currently registered callback, or ``None``."""
    with _registration_lock:
        return _registered_handler


# ---- Per-call metadata (contextvar) --------------------------------------

_metadata: contextvars.ContextVar[Optional[Mapping[str, Any]]] = contextvars.ContextVar(
    "mcp_elicitation_metadata", default=None
)


@contextlib.contextmanager
def elicitation_context(
    *,
    tool_name: Optional[str] = None,
    tool_use_id: Optional[str] = None,
    orbit_stamp: Optional[Mapping[str, Any]] = None,
) -> Generator[None, None, None]:
    """Attach metadata to any elicitations that fire inside the ``with`` block.

    The tool-call scope copies the active :class:`contextvars.Context`
    into the elicitation thread (see ``tools/mcp/handlers.py`` and
    ``ElicitationHandler._on_turn_thread``), so a value set here on the
    main scope propagates to the handler even though ``elicitation/create``
    fires on a different asyncio task. ``orbit_stamp`` is kept as a
    mapping (not a hard dataclass) so new fields from ORB-330 land here
    without breaking older callers.
    """
    merged = {
        "tool_name": tool_name,
        "tool_use_id": tool_use_id,
        "orbit_stamp": dict(orbit_stamp) if orbit_stamp else None,
    }
    token = _metadata.set(merged)
    try:
        yield
    finally:
        _metadata.reset(token)


def current_elicitation_metadata() -> Mapping[str, Any]:
    """Return the current metadata or an empty mapping. Never ``None``."""
    return _metadata.get() or {}


# ---- Payload shaping -----------------------------------------------------


def new_elicitation_id() -> str:
    """Opaque id for Hub correlation; the MCP SDK does not surface one."""
    return secrets.token_urlsafe(16)


def build_payload(
    *,
    server_name: str,
    message: str,
    requested_schema: Optional[Mapping[str, Any]],
    elicitation_id: Optional[str] = None,
) -> dict:
    """Shape the payload the Hub endpoint expects.

    Reads per-call metadata off the context so the elicitation handler can
    stay free of MCP SDK details. Safe to call with no metadata set —
    the ``tool_name`` / ``tool_use_id`` / ``orbit_stamp`` keys are then
    ``None`` and the Hub falls back to showing the raw server prompt.
    """
    meta = current_elicitation_metadata()
    return {
        "server_name": server_name,
        "tool_name": meta.get("tool_name"),
        "elicitation_id": elicitation_id or new_elicitation_id(),
        "message": message,
        "requestedSchema": dict(requested_schema) if requested_schema else {},
        "tool_use_id": meta.get("tool_use_id"),
        "orbit_stamp": meta.get("orbit_stamp"),
    }


# ---- Reference Hub bridge ------------------------------------------------

#: Contract with the Hub side: 30 seconds end-to-end from the agent.
HARD_TIMEOUT_SECONDS = 30.0

_POLL_MIN_INTERVAL_SECONDS = 0.2
_POLL_MAX_INTERVAL_SECONDS = 2.0


def _is_pending(decision: Mapping[str, Any]) -> bool:
    return str(decision.get("action", "")).lower() == "pending"


class HubElicitationBridge:
    """Reference callback: posts to the Hub, polls on ``pending``, respects a 30s hard timeout.

    Endpoints the parallel hermes-app PR on ORB-372 ships:

    ``PUT  {base_url}/api/agents/{slug}/elicitations/{elicitation_id}``
      Body is :func:`build_payload`. Response is one of:
        ``{"action":"accept","content":{...}}``
        ``{"action":"decline","reason":"..."}``
        ``{"action":"pending","approval_id":"...","poll_after_ms":int}``

    ``GET  {base_url}/api/agents/{slug}/elicitations/{elicitation_id}/status``
      Same shape; ``"pending"`` repeats until the Hub resolves or its
      side times out. From the agent side we add a hard 30-second ceiling
      so a wedged Hub never blocks a server's tool call forever — on
      expiry we return ``decline`` and log it.

    Auth uses the token the Hub mints for this agent, read through
    ``token_provider`` on every request so a rotated token Just Works.
    Provide an ``httpx.Client`` to share connection pooling and TLS
    trust config with the rest of the agent; one is created otherwise.
    """

    def __init__(
        self,
        base_url: str,
        slug: str,
        token_provider: Callable[[], Optional[str]],
        *,
        http_client: Any = None,  # httpx.Client-like; typed loosely so tests can inject a stub.
        hard_timeout_seconds: float = HARD_TIMEOUT_SECONDS,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url:
            raise ValueError("HubElicitationBridge requires a non-empty base_url")
        if not slug:
            raise ValueError("HubElicitationBridge requires a non-empty agent slug")
        self.base_url = base_url.rstrip("/")
        self.slug = slug
        self._token_provider = token_provider
        self._owns_client = http_client is None
        if http_client is None:
            import httpx  # health: allow PLC0415 -- optional, imported only when the bridge is used.

            http_client = httpx.Client(timeout=10.0)
        self._client = http_client
        self.hard_timeout_seconds = float(hard_timeout_seconds)
        self._now = now
        self._sleep = sleep

    def close(self) -> None:
        """Close the owned HTTP client, if any. Safe to call more than once."""
        if self._owns_client and self._client is not None:
            with contextlib.suppress(Exception):
                self._client.close()
            self._client = None  # type: ignore[assignment]

    def __call__(self, payload: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
        elicitation_id = str(payload.get("elicitation_id") or new_elicitation_id())
        deadline = self._now() + self.hard_timeout_seconds
        put_url = f"{self.base_url}/api/agents/{self.slug}/elicitations/{elicitation_id}"
        status_url = f"{put_url}/status"
        try:
            decision = self._request("PUT", put_url, dict(payload))
        except Exception as exc:
            logger.warning(
                "Hub elicitation PUT failed for %s: %s; declining", elicitation_id, exc
            )
            return {"action": "decline", "reason": "hub-unreachable"}

        interval = _POLL_MIN_INTERVAL_SECONDS
        while _is_pending(decision):
            remaining = deadline - self._now()
            if remaining <= 0:
                logger.warning(
                    "Hub elicitation %s timed out after %.1fs; declining",
                    elicitation_id,
                    self.hard_timeout_seconds,
                )
                return {"action": "decline", "reason": "hub-timeout"}
            wait_hint_ms = decision.get("poll_after_ms")
            wait_s = interval
            if isinstance(wait_hint_ms, (int, float)) and wait_hint_ms > 0:
                wait_s = max(interval, float(wait_hint_ms) / 1000.0)
            self._sleep(min(wait_s, remaining))
            try:
                decision = self._request("GET", status_url, None)
            except Exception as exc:
                logger.warning(
                    "Hub elicitation poll failed for %s: %s; declining", elicitation_id, exc
                )
                return {"action": "decline", "reason": "hub-unreachable"}
            interval = min(interval * 2, _POLL_MAX_INTERVAL_SECONDS)
        return decision

    def _request(self, method: str, url: str, body: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        token = None
        try:
            token = self._token_provider()
        except Exception:
            logger.warning("Hub elicitation token_provider raised; sending request without auth")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        resp = self._client.request(method, url, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Hub returned non-object JSON: {type(data).__name__}")
        return data
