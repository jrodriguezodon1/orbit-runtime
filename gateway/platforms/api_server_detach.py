"""Orbit: replies that outlive their client, and MCP reloads without a restart (ORB-520).

``POST /api/sessions/{id}/chat/stream`` with ``"detach_on_disconnect": true`` keeps its turn running
when the client goes away (a Hub deploy drops every stream). The turn's own end-of-turn work runs as
usual: rows persist, settlement runs, and ``GET /v1/runs/{run_id}`` records the final ``output``. Its
frames are mirrored into the run's event log, so a client re-attaches with
``GET /v1/runs/{run_id}/events`` (``Last-Event-ID`` / ``?last_seq=`` = the last chat-stream ``seq``
it saw). An explicit stop (``POST /v1/runs/{run_id}/stop``) still interrupts it. Without the field
a disconnect interrupts the turn, as before.

``POST /api/mcp/reload`` brings the live MCP servers in step with ``mcp_servers`` in config (the
housekeeping reconcile, run now) once no turn is running; each agent adopts the new tool set at its
next turn's between-turns refresh, so no gateway restart and no live turn is cut.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from contextlib import suppress
from typing import Any

from aiohttp import web

logger = logging.getLogger(__name__)

DETACH_FIELD = "detach_on_disconnect"
DETACHED_BACKLOG = 20000  # a long agentic turn's deltas; past it a re-attach gets ``replay.truncated``
MCP_RELOAD_IDLE_WAIT = 600.0  # seconds a reload waits for running turns before it applies anyway
_NEVER_SWEPT = float("inf")


class _MirrorQueue(asyncio.Queue):
    """The chat stream's queue, every frame also appended to the run's event log. After the client
    disconnects (``local`` off) frames go only to the log, so nothing piles up unread."""

    def __init__(self, adapter: Any, run_id: str, stream: Any) -> None:
        super().__init__()
        self.adapter, self.run_id, self.stream, self.local = adapter, run_id, stream, True

    def put_nowait(self, item: Any) -> None:
        if item is None:
            self.stream.put_nowait(None)
            # Finished: the transport TTL starts now (a live turn's log is never swept).
            self.adapter.__dict__.get("_detached_run_queues", {}).pop(self.run_id, None)
            if self.run_id in self.adapter._run_streams_created:
                self.adapter._run_streams_created[self.run_id] = time.time()
        else:
            name, payload = item
            # The log's seq IS the frame's chat-stream seq, so a client's last seen ``seq`` is its cursor.
            self.stream.next_seq = payload.get("seq", self.stream.next_seq)
            self.stream.put_nowait({"event": name, **payload})
        if self.local:
            super().put_nowait(item)


def detachable(adapter: Any, body: Any, events: Any, run_id: str) -> Any:
    """*events* (a ``_SessionEventQueue``), mirrored into a run event log when *body* opts in."""
    if not isinstance(body, dict) or body.get(DETACH_FIELD) is not True:
        return events
    from gateway.platforms.api_server_runs import _RunStream
    stream = adapter._run_streams[run_id] = _RunStream()
    stream.backlog = deque(maxlen=DETACHED_BACKLOG)
    stream.next_seq = stream.first_seq = 1  # log seq == the chat stream's ``seq`` (both count from 1)
    adapter._run_streams_created[run_id] = _NEVER_SWEPT
    events.queue = _MirrorQueue(adapter, run_id, stream)
    adapter.__dict__.setdefault("_detached_run_queues", {})[run_id] = events.queue
    return events


def release(adapter: Any, run_id: str) -> bool:
    """On a client disconnect: True when *run_id* opted to keep running (the caller must not
    interrupt it), after detaching its stream."""
    queue = adapter.__dict__.get("_detached_run_queues", {}).pop(run_id, None)
    if queue is None:
        return False
    queue.local = False
    while not queue.empty():
        queue.get_nowait()
    logger.info("Session SSE client disconnected; run %s keeps running (detached)", run_id)
    return True


async def drain_on_disconnect(adapter: Any, run_id: str, task: asyncio.Task, *, interrupt_message: str,
                              shield_wait: bool) -> None:
    """A chat-stream client went away: a detached turn runs on; any other is interrupted, its live run
    control refs kept until the executor-backed turn actually exits."""
    if release(adapter, run_id):
        return
    agent = adapter._active_run_agents.get(run_id)
    if agent is None:
        if not task.done():
            task.cancel()
            with suppress(Exception):
                await task
        return
    with suppress(Exception):
        agent.interrupt(interrupt_message)
    if not task.done():
        with suppress(Exception):
            await (asyncio.shield(task) if shield_wait else task)


def _busy_turns(adapter: Any) -> int:
    runner = getattr(adapter, "gateway_runner", None)
    count = getattr(runner, "_running_agent_count", None)
    return len(adapter._active_run_agents) + (count() if callable(count) else 0)


def _reconcile_mcp(runner: Any) -> dict[str, Any]:
    from gateway.run_profile_reconcile import _for_each_served_profile
    from tools.mcp import manager as discovery
    from tools.mcp.auth import suppress_interactive_oauth
    results: dict[str, Any] = {}

    def body(profile: str) -> None:
        with suppress_interactive_oauth():
            discovery.retry_mcp_connections_now()
            result = discovery.reconcile_mcp_servers_with_config()
            failed = discovery.mcp_servers_not_connected()
        added = [name for name in result.get("added", []) if name not in failed]
        results[profile] = {**result, "added": added, "unavailable": failed}

    _for_each_served_profile(runner, body)
    return results


async def _reload_when_idle(adapter: Any, deadline: float) -> dict[str, Any]:
    while _busy_turns(adapter) and time.monotonic() < deadline:
        await asyncio.sleep(1.0)
    return await asyncio.to_thread(_reconcile_mcp, adapter.gateway_runner)


async def _handle_mcp_reload(adapter: Any, request: web.Request) -> web.Response:
    """POST /api/mcp/reload — reconcile MCP servers with config now, or once running turns end."""
    auth_err = adapter._check_auth(request)
    if auth_err:
        return auth_err
    if getattr(adapter, "gateway_runner", None) is None:
        return web.json_response({"error": {"message": "No gateway runner", "code": "unavailable"}}, status=503)
    busy = _busy_turns(adapter)
    if busy:
        pending = adapter.__dict__.get("_mcp_reload_pending")
        if pending is None or pending.done():
            task = asyncio.create_task(_reload_when_idle(adapter, time.monotonic() + MCP_RELOAD_IDLE_WAIT))
            adapter.__dict__["_mcp_reload_pending"] = task
            adapter._track_background_task(task)
        return web.json_response({"status": "scheduled", "running_turns": busy}, status=202)
    try:
        profiles = await asyncio.to_thread(_reconcile_mcp, adapter.gateway_runner)
    except Exception:
        logger.exception("MCP reload failed")
        return web.json_response({"error": {"message": "MCP reload failed", "code": "mcp_reload_failed"}}, status=500)
    return web.json_response({"status": "reloaded", "profiles": profiles})


def _http_routes(adapter: Any) -> list[tuple[str, str, Any]]:
    return [("POST", "/api/mcp/reload", lambda request: _handle_mcp_reload(adapter, request))]
