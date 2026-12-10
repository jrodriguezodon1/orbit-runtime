"""Orbit: ``GET /api/status/activity``, a live "is this agent busy?" read for box sync (ORB-520).

The counts are the ones the shutdown drain waits on (``GatewayRunner._drain_work_counts``), read live
from the running gateway, plus ``admissions_pending``: messages a platform adapter has taken in and not
finished. That covers a debounced text batch, a follow-up queued behind a running turn, and a session
task from the moment the message is admitted (before any model call) until its reply is sent. ``busy``
is true while any of them is non-zero, so a restart decided on ``busy == false`` cuts no reply.
"""
from __future__ import annotations

import logging
from typing import Any

from aiohttp import web

logger = logging.getLogger(__name__)


def _admissions_pending(runner: Any) -> int:
    pending = 0
    for adapter in list((getattr(runner, "adapters", None) or {}).values()):
        pending += len(getattr(adapter, "_pending_text_batches", None) or {})
        pending += len(getattr(adapter, "_pending_messages", None) or {})
        tasks = getattr(adapter, "_session_tasks", None) or {}
        pending += sum(1 for task in list(tasks.values()) if not getattr(task, "done", lambda: True)())
    return pending


def activity(adapter: Any) -> dict[str, Any]:
    """The live activity counts; ``busy`` when any is non-zero."""
    runner = getattr(adapter, "gateway_runner", None)
    agents = cron = api = deferred = delegations = admissions = 0
    if runner is not None:
        try:
            agents, cron, api, deferred, delegations = runner._drain_work_counts()
        except Exception:
            logger.debug("activity: drain work counts unavailable", exc_info=True)
            api = adapter.active_agent_work_count()
        admissions = _admissions_pending(runner)
    else:
        api = adapter.active_agent_work_count()
    counts = {"active_agents": agents, "api_server_runs": api, "cron_jobs": cron,
              "admissions_pending": admissions, "deferred_workers": deferred,
              "background_delegations": delegations}
    return {"busy": any(counts.values()), **counts}


async def _handle_activity(adapter: Any, request: web.Request) -> web.Response:
    """GET /api/status/activity (Bearer API key)."""
    auth_err = adapter._check_auth(request)
    return auth_err or web.json_response(activity(adapter))


def _http_routes(adapter: Any) -> list[tuple[str, str, Any]]:
    return [("GET", "/api/status/activity", lambda request: _handle_activity(adapter, request))]
