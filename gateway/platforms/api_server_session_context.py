"""``GET /api/sessions/{id}/context`` and ``POST /api/sessions/{id}/compress`` (ORB-507).

The context meter the TUI/Desktop read over JSON-RPC (``session.context_breakdown`` / ``session.usage``), for
HTTP clients of the API server. Both act on the session's live compaction tip: a chat continued after a
rotating compaction lives in a child of the addressed id (an in-place compaction keeps the id).

- With the session's resident agent (the gateway's cached agent, or a ``/v1/runs`` agent mid-turn) the figure
  is ``compute_session_context_breakdown`` exactly as ``session.context_breakdown`` computes it.
- Without one, it is the agentless read the owner gives an idle session (``gateway.session_tui_reads``): the
  stored prompt and tools pin plus the tip's transcript, against the window the next turn would get from the
  profile's config. Always ``estimated: true``.

Compress goes through the owner's revision-fenced ``session.mutate(compress)`` (the TUI's and the messaging
``/compress`` path) when a session authority is serving, else through ``compress_now`` on a fresh agent (the
manual-compress core every surface shares). A turn in flight on the session is a 409.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)

_CAPABILITIES = frozenset({"session:read", "session:control"})


def _http_routes(self) -> list[tuple[str, str, Any]]:
    async def context(request):
        return await handle_session_context(self, request)

    async def compress(request):
        return await handle_session_compress(self, request)

    return [("GET", "/api/sessions/{session_id}/context", context),
            ("POST", "/api/sessions/{session_id}/compress", compress)]


def _error(message: str, status: int, code: str) -> Any:
    from gateway.platforms.api_server import _error_response
    return _error_response(message, status, code=code)


# -- resolution -----------------------------------------------------------------------------------------------


def _authority_ref(self, session_id: str):
    """``(authority, ref)`` for the session's live entry (keyed by its lineage root), or ``(None, None)``
    when no session authority serves this profile (a standalone API server)."""
    from gateway.session_authorities import active_authority
    from gateway.session_contract import SessionActor, SessionRef
    authority = active_authority(self.gateway_runner) if self.gateway_runner is not None else None
    if authority is None:
        return None, None
    ref = SessionRef(authority.profile_id, authority.logical_owner(session_id))
    actor = SessionActor("api", authority.profile_id, _CAPABILITIES, "api-context:" + uuid.uuid4().hex)
    authority.authorize(actor, ref, "session:read")  # restores a cold session's live entry
    return authority, (ref, actor)


def _resident_agent(self, authority, ref, tip: str):
    """The agent holding the session now: the authority's cached agent, else a ``/v1/runs`` agent on the tip."""
    if authority is not None:
        with contextlib.suppress(Exception):
            if (agent := authority.agent(ref)) is not None:
                return agent
    for agent in list(getattr(self, "_active_run_agents", {}).values()):
        if getattr(agent, "session_id", None) == tip:
            return agent
    return None


def _model_history(store, tip: str) -> list[dict[str, Any]]:
    from gateway.session_tui_reads import _model_history as model_history
    return model_history(store, tip)


def _stored_window_and_trigger(self, row, conversation_model: Optional[str]) -> tuple[int, int]:
    """``(window, compact_at)`` the session's next turn would get, from the profile's config, offline."""
    from agent.agent_init import _compression_threshold
    from agent.context_compressor import ContextCompressor
    from gateway.run import _load_gateway_config, _resolve_gateway_model
    from gateway.session_tui_reads import _idle_lookup, _idle_route
    from hermes_cli.config import DEFAULT_CONFIG, cfg_get
    config = _load_gateway_config()
    model = conversation_model or _resolve_gateway_model(config)
    window = _idle_lookup(config, model, row)
    if not window:
        return 0, 0
    provider, _base_url = _idle_route(config, model, row)
    options: dict[str, Any] = dict(raw) if isinstance(raw := config.get("compression"), dict) else {}
    from types import SimpleNamespace
    percent, _notice = _compression_threshold(SimpleNamespace(model=model, provider=provider), options)
    thresholds = options.get("model_thresholds")
    compressor = ContextCompressor(
        model, threshold_percent=percent, provider=provider, quiet_mode=True,
        model_thresholds={str(k): float(v) for k, v in thresholds.items()} if isinstance(thresholds, dict) else None,
        threshold_tokens_cap=options.get("threshold_tokens", cfg_get(DEFAULT_CONFIG, "compression", "threshold_tokens")))
    return window, compressor.preview_threshold_tokens(model, window, provider)


def context_payload(self, store, tip: str, agent, *, compressions: int) -> dict[str, Any]:
    """The meter for *tip*: the shared breakdown (live agent or stored), in the API's shape. Blocking."""
    conversation = _model_history(store, tip)
    if agent is not None:
        from agent.context_breakdown import compute_session_context_breakdown
        payload = compute_session_context_breakdown(agent, conversation)
        comp = getattr(agent, "context_compressor", None)
        used, maximum = int(payload.get("context_used") or 0), int(payload.get("context_max") or 0)
        estimated = bool(payload.get("context_estimated"))
        compact_at = int(getattr(comp, "threshold_tokens", 0) or 0)
        compressions = max(compressions, int(getattr(comp, "compression_count", 0) or 0))
    else:
        from gateway.session_tui_reads import _stored_breakdown
        row = store.sessions.get(tip)
        payload = _stored_breakdown(row, conversation, {}, tip=tip, store=store)
        stored_model = self._stored_session_model({"model": getattr(row, "model", None)})
        maximum, compact_at = _stored_window_and_trigger(self, row, stored_model)
        # The last provider reading while it still prices this transcript, else the category estimate.
        used = int(payload.get("context_used") or 0) or int(payload.get("estimated_total") or 0)
        used, estimated = (min(used, maximum) if maximum else used), True
    return {
        "used": used, "max": maximum,
        "percent": max(0, min(100, round(used / maximum * 100))) if maximum else 0,
        "estimated": estimated, "compact_at": compact_at, "compressions": compressions,
        "categories": [{"name": c.get("id"), "tokens": int(c.get("tokens") or 0)}
                       for c in payload.get("categories") or []],
    }


async def _read_context(self, session_id: str) -> tuple[str, dict[str, Any]]:
    """``(tip, payload)`` for an existing session (the caller 404s unknown ids)."""
    from gateway.platforms.api_server_runs import _resolve_live_session_id
    from gateway.session_usage import carried_compression_count
    tip = await _resolve_live_session_id(self, session_id)
    authority, owned = _authority_ref(self, session_id)
    ref = owned[0] if owned else None
    agent = _resident_agent(self, authority, ref, tip)
    live = authority.sessions.get(ref.session_id) if authority is not None and ref is not None else None
    compressions = carried_compression_count(live, agent) if live is not None else 0
    store = self._store_beside(await self._ensure_store_async())
    with self._profile_scope(_request_profile()):
        payload = await asyncio.to_thread(context_payload, self, store, tip, agent, compressions=compressions)
    return tip, payload


def _request_profile():
    from gateway.platforms.api_server import _api_request_profile
    return _api_request_profile.get()


# -- handlers -------------------------------------------------------------------------------------------------


async def handle_session_context(self, request: Any) -> Any:
    """GET /api/sessions/{session_id}/context."""
    from aiohttp import web
    if (auth_err := self._check_auth(request)) is not None:
        return auth_err
    session_id = request.match_info["session_id"]
    _session, err = await self._get_existing_session_or_404(session_id)
    if err:
        return err
    from persistence import AuthorityRefusal
    try:
        tip, payload = await _read_context(self, session_id)
    except AuthorityRefusal as exc:
        return _refusal(exc)
    return web.json_response({"session_id": session_id, "tip_session_id": tip, **payload})


async def handle_session_compress(self, request: Any) -> Any:
    """POST /api/sessions/{session_id}/compress — manual compaction of the live tip."""
    from aiohttp import web
    if (auth_err := self._check_auth(request)) is not None:
        return auth_err
    session_id = request.match_info["session_id"]
    _session, err = await self._get_existing_session_or_404(session_id)
    if err:
        return err
    from persistence import AuthorityRefusal
    from persistence.core.errors import MUTATION_GUARD_REFUSALS
    try:
        _tip, before = await _read_context(self, session_id)
        authority, owned = _authority_ref(self, session_id)
        if authority is not None:
            status = await _compress_on_owner(authority, *owned)
        else:
            status = await _compress_in_process(self, session_id)
        _tip, after = await _read_context(self, session_id)
    except MUTATION_GUARD_REFUSALS:
        return _busy()
    except AuthorityRefusal as exc:
        return _refusal(exc)
    return web.json_response({"ok": status == "compressed", "status": status, "before": before["used"],
                              "after": after["used"], "compressions": after["compressions"]})


def _busy() -> Any:
    return _error("A turn is running on this session; compress when it finishes", 409, "session_busy")


def _refusal(exc) -> Any:
    reason = getattr(exc, "reason", "") or "refused"
    if reason == "not_found":
        return _error(str(exc), 404, "session_not_found")
    if reason in {"session_busy", "compression_in_progress", "turn_lease_lost"}:
        return _busy()
    status = 503 if reason in {"runtime_draining", "storage_unavailable"} else 409
    return _error(reason, status, reason)


async def _compress_on_owner(authority, ref, actor) -> str:
    """The owner's ``session.mutate(compress)``; ``compressed`` or the prepare's read-only status (``noop``)."""
    from gateway.session_mutations import mutate_session
    from persistence import AuthorityRefusal
    handle = authority._handle(ref)
    if handle.execution_state in {"running", "waiting", "unknown"}:
        raise AuthorityRefusal("session_busy")
    result = await mutate_session(authority, actor, ref, {
        "session_id": ref.session_id, "request_id": f"api-compress:{uuid.uuid4().hex}",
        "expected_revision": handle.revision, "expected_generation": handle.execution_generation,
        "operation": "compress", "payload": {"focus": ""}})
    return str(result.get("status") or "compressed") if isinstance(result, dict) else "compressed"


async def _compress_in_process(self, session_id: str) -> str:
    """No session authority: ``compress_now`` on a fresh agent bound to the tip, as a chat turn builds it."""
    from agent.conversation_compression import finalize_context_engine_compression_notification
    from agent.conversation_compression_manual import CompressRequest, compress_now
    from gateway.platforms.api_server_runs import _resolve_live_session_id
    from persistence import AuthorityRefusal
    tip = await _resolve_live_session_id(self, session_id)
    if any(getattr(a, "session_id", None) in {session_id, tip}
           for a in list(getattr(self, "_active_run_agents", {}).values())):
        raise AuthorityRefusal("session_busy")
    history = await self._conversation_history_for_session(tip)
    session, _err = await self._get_existing_session_or_404(tip)
    profile = _request_profile()

    def run() -> str:
        with self._profile_scope(profile):
            agent = self._create_agent(session_id=tip, session_model=self._stored_session_model(session or {}))
            try:
                result = compress_now(agent, history, CompressRequest(), task_id=tip)
                if result.status == "lock_skipped":
                    raise AuthorityRefusal("compression_in_progress")
                finalize_context_engine_compression_notification(agent, committed=result.committed)
                return "compressed" if result.committed else "noop"
            finally:
                with contextlib.suppress(Exception):
                    agent.close()
    return await asyncio.to_thread(run)
